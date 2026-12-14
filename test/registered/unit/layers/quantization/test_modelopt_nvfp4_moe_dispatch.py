"""CPU unit tests for NVFP4 fused-MoE backend dispatch in ModelOptNvFp4FusedMoEMethod.apply.

apply() picks the kernel path from the backend the method resolved in
__init__, not from the process-wide MoE runner backend, which
speculative decoding changes after the weights were prepared. These tests pin
that for the FlashInfer TRT-LLM path, which serves the regular and the routed
TRT-LLM backend from one weight prep.

The platform check and the runner are stubbed and the layer is a bag of small
tensors, so the tests stay on CPU; the kernels are covered on-device.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

# Import modelopt_quant before flashinfer_trtllm (see
# test_modelopt_nvfp4_moe_scales.py for the circular-import reason).
# isort: off
from sglang.srt.layers.quantization import fp4_utils, modelopt_quant
from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.moe.fused_moe_triton.layer import (
    _fuses_routed_scaling_factor_in_topk,
)

# isort: on
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    RoutingMethodType,
)
from sglang.srt.runtime_context import get_flags
from sglang.test.test_utils import CustomTestCase

NUM_EXPERTS = 8
HIDDEN = 64
INTERMEDIATE = 32


class _Runner:
    """Records the quant_info apply() hands to the runner."""

    def __init__(self):
        self.calls = []

    def run(self, dispatch_output, quant_info):
        self.calls.append((dispatch_output, quant_info))
        return "combine-input"


class TestNvFp4MoeDispatch(CustomTestCase):
    def test_hybrid_nvfp4_dispatches_draft_experts(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.srt.layers.quantization import fp8
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            Mxfp4FlashinferTrtllmMoEMethod,
        )
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            Mxfp4MarlinMoEMethod,
        )
        from sglang.test.test_utils import published_topology

        config = modelopt_quant.HybridFp8NvFp4Config(
            fp8.Fp8Config(is_fp4_experts=True),
            modelopt_quant.ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                group_size=16,
                exclude_modules=["stages.*"],
            ),
        )
        layer = FusedMoE.__new__(FusedMoE)
        draft_prefix = "stages.0.mlp.experts"

        with (
            published_topology(moe_runner_backend="marlin"),
            mock.patch.object(modelopt_quant, "get_platform") as get_platform,
            mock.patch.object(modelopt_quant, "ModelOptNvFp4FusedMoEMethod") as nvfp4,
        ):
            initialize_moe_config()
            self.assertIs(
                config.get_quant_method(layer, "model.layers.0.mlp.experts"),
                nvfp4.return_value,
            )
            nvfp4.assert_called_once_with(config.nvfp4_config)

            for arch, expected in (
                ("sm90", Mxfp4MarlinMoEMethod),
                ("sm120", Mxfp4MarlinMoEMethod),
                ("sm100", Mxfp4FlashinferTrtllmMoEMethod),
            ):
                with self.subTest(arch=arch):
                    get_platform.return_value = SimpleNamespace(
                        is_sm90=arch == "sm90", is_sm120=arch == "sm120"
                    )
                    self.assertIsInstance(
                        config.get_quant_method(layer, draft_prefix), expected
                    )

    def test_fp4_humming_selects_humming_moe_runner_when_moe_backend_is_auto(self):
        for capability in ((8, 0), (8, 6), (8, 9)):
            with self.subTest(capability=capability):
                config = MoeRunnerConfig(
                    num_experts=NUM_EXPERTS,
                    num_local_experts=NUM_EXPERTS,
                    hidden_size=HIDDEN,
                    intermediate_size_per_partition=INTERMEDIATE,
                    activation="silu",
                    is_gated=True,
                )
                runner = _Runner()
                with (
                    mock.patch.object(
                        fp4_utils,
                        "FP4_GEMM_RUNNER_BACKEND",
                        Fp4GemmRunnerBackend.HUMMING,
                    ),
                    get_flags().moe.override(
                        runner_backend=MoeRunnerBackend.AUTO,
                        a2a_backend=MoeA2ABackend.NONE,
                    ),
                    mock.patch.object(
                        modelopt_quant,
                        "get_platform",
                        return_value=SimpleNamespace(is_blackwell=False),
                    ),
                    mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
                    mock.patch.object(
                        modelopt_quant,
                        "_worker_device_capability",
                        return_value=capability,
                    ),
                    mock.patch.object(modelopt_quant, "MoeRunner", return_value=runner),
                ):
                    method = ModelOptNvFp4FusedMoEMethod(
                        SimpleNamespace(use_per_token_activation=False, is_w4a16=False)
                    )
                    method.create_moe_runner(SimpleNamespace(), config)
                    with get_flags().moe.override(
                        runner_backend=MoeRunnerBackend.MARLIN
                    ):
                        explicit = ModelOptNvFp4FusedMoEMethod(
                            SimpleNamespace(
                                use_per_token_activation=False, is_w4a16=False
                            )
                        )
                        explicit.create_moe_runner(SimpleNamespace(), config)
                        self.assertIs(
                            explicit.get_moe_runner_backend(None),
                            MoeRunnerBackend.MARLIN,
                        )
                    with (
                        mock.patch.object(
                            fp4_utils,
                            "FP4_GEMM_RUNNER_BACKEND",
                            Fp4GemmRunnerBackend.AUTO,
                        ),
                        get_flags().moe.override(
                            runner_backend=MoeRunnerBackend.HUMMING
                        ),
                    ):
                        explicit_humming = ModelOptNvFp4FusedMoEMethod(
                            SimpleNamespace(
                                use_per_token_activation=False, is_w4a16=False
                            )
                        )
                        explicit_humming.create_moe_runner(SimpleNamespace(), config)
                        self.assertIs(
                            explicit_humming.get_moe_runner_backend(None),
                            MoeRunnerBackend.HUMMING,
                        )

                self.assertIs(method.runner, runner)
                self.assertIs(
                    method.get_moe_runner_backend(None), MoeRunnerBackend.HUMMING
                )
                # HummingRunnerCore applies routed_scaling_factor inside the runner,
                # so top-k must NOT pre-multiply it.
                self.assertFalse(
                    _fuses_routed_scaling_factor_in_topk(
                        method, MoeRunnerBackend.HUMMING
                    )
                )
                layer = SimpleNamespace(_mega_moe_nvfp4=False)
                dispatch_output = object()
                # The global backend can differ during speculative decoding. apply()
                # must keep using the layer's cached Humming runner and payload.
                with get_flags().moe.override(runner_backend=MoeRunnerBackend.MARLIN):
                    self.assertEqual(
                        method.apply(layer, dispatch_output), "combine-input"
                    )
                ((seen_dispatch, quant_info),) = runner.calls
                self.assertIs(seen_dispatch, dispatch_output)
                self.assertEqual(type(quant_info).__name__, "HummingMoeQuantInfo")
                self.assertIs(quant_info.layer, layer)

    def test_humming_w4a16_warns_only_on_sm89_plus(self):
        for capability, fp8_supported in (((8, 0), False), ((8, 9), True)):
            with (
                self.subTest(capability=capability),
                get_flags().moe.override(
                    runner_backend=MoeRunnerBackend.HUMMING,
                    a2a_backend=MoeA2ABackend.NONE,
                ),
                mock.patch.object(
                    modelopt_quant,
                    "get_platform",
                    return_value=SimpleNamespace(is_blackwell=False),
                ),
                mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
                mock.patch.object(
                    modelopt_quant,
                    "_worker_device_capability",
                    return_value=capability,
                ),
                mock.patch.object(
                    modelopt_quant,
                    "humming_fp8_supported",
                    return_value=fp8_supported,
                ),
                mock.patch.object(modelopt_quant.logger, "warning_once") as warn,
            ):
                method = ModelOptNvFp4FusedMoEMethod(
                    SimpleNamespace(use_per_token_activation=False, is_w4a16=True)
                )
                self.assertIs(
                    method.get_moe_runner_backend(None), MoeRunnerBackend.HUMMING
                )
                if fp8_supported:
                    warn.assert_called_once()
                    self.assertIn("to FP8", warn.call_args.args[0])
                else:
                    warn.assert_not_called()

    def test_humming_fp8_linear_handles_unserialized_scalar_channel_and_sentinel_scales(
        self,
    ):
        from sglang.srt.layers.quantization.fp8_utils import Fp8GemmRunnerBackend
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptFp8Config,
            ModelOptFp8LinearMethod,
        )

        with (
            mock.patch.object(
                modelopt_quant,
                "get_fp8_gemm_runner_backend",
                return_value=Fp8GemmRunnerBackend.HUMMING,
            ),
            mock.patch.object(
                modelopt_quant, "humming_fp8_supported", return_value=True
            ),
            mock.patch.object(modelopt_quant, "is_cuda", return_value=False),
            mock.patch.object(modelopt_quant.logger, "warning_once") as warn,
        ):
            unserialized = ModelOptFp8LinearMethod(
                ModelOptFp8Config(is_checkpoint_fp8_serialized=False)
            )
            self.assertFalse(unserialized.use_humming)
            warn.assert_called_once()

            serialized = ModelOptFp8LinearMethod(
                ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
            )
            self.assertTrue(serialized.use_humming)

        # 1. 0-D scalar weight_scale and unloaded sentinel input_scale.
        seen_layers = []

        def _capture(layer):
            seen_layers.append(
                (
                    layer.weight_scale.data.clone(),
                    hasattr(layer, "input_scale"),
                )
            )

        with mock.patch.object(
            modelopt_quant, "prepare_fp8_layer_for_humming", side_effect=_capture
        ):
            layer_scalar = torch.nn.Module()
            layer_scalar.logical_widths = [8]
            layer_scalar.weight_scale = torch.nn.Parameter(
                torch.tensor(0.25), requires_grad=False
            )
            layer_scalar.input_scale = torch.nn.Parameter(
                torch.full((1,), torch.finfo(torch.float32).min), requires_grad=False
            )
            serialized.process_weights_after_loading(layer_scalar)

            # 2. Already per-channel weight_scale on a single-partition layer.
            layer_channel = torch.nn.Module()
            layer_channel.logical_widths = [8]
            ch_scales = torch.linspace(0.1, 0.8, 8)
            layer_channel.weight_scale = torch.nn.Parameter(
                ch_scales.clone(), requires_grad=False
            )
            layer_channel.input_scale = torch.nn.Parameter(
                torch.tensor([0.5]), requires_grad=False
            )
            serialized.process_weights_after_loading(layer_channel)

        torch.testing.assert_close(seen_layers[0][0], torch.tensor([0.25]))
        self.assertFalse(seen_layers[0][1])
        torch.testing.assert_close(seen_layers[1][0], ch_scales)
        self.assertTrue(seen_layers[1][1])

    def test_humming_override_and_empty_lm_head_metas_and_moe_fusion_guards(self):
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
        from sglang.srt.layers.moe.moe_runner import humming as humming_runner
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptFp4Config,
            ModelOptFp4LinearMethod,
            ModelOptFp8Config,
            ModelOptMixedPrecisionConfig,
        )

        # --quantization humming must not be overridden back to modelopt_*.
        for cfg_cls, hf_cfg in (
            (ModelOptFp8Config, {"quant_method": "modelopt_fp8"}),
            (ModelOptFp4Config, {"quant_method": "modelopt_fp4"}),
            (ModelOptMixedPrecisionConfig, {"quant_method": "modelopt_mixed"}),
        ):
            self.assertIsNone(cfg_cls.override_quantization_method(hf_cfg, "humming"))

        # Empty or None humming_metas on an unquantized lm_head must not raise.
        method = ModelOptFp4LinearMethod(ModelOptFp4Config())
        for bad_metas in (None, {}):
            lm_head = SimpleNamespace(
                weight=torch.empty((8, 8), dtype=torch.bfloat16),
                humming_metas=bad_metas,
            )
            self.assertFalse(should_apply_lm_head_quant_method(lm_head, method))

        # W2 SiLU+FP8 fusion must refuse non-gated, custom alpha/beta, and fp32-keep.
        for cfg_kwargs in (
            {"is_gated": False},
            {"gemm1_alpha": 1.702},
            {"gemm1_beta": 1.0},
            {"silu_mul_keep_fp32": True},
            {"swiglu_limit": 7.0},
        ):
            runner = object.__new__(humming_runner.HummingRunnerCore)
            runner.activation = "silu"
            runner.swiglu_limit = cfg_kwargs.get("swiglu_limit")
            runner.config = MoeRunnerConfig(**cfg_kwargs)
            runner.layer = SimpleNamespace(humming_metas={"w2": SimpleNamespace()})
            self.assertFalse(runner._can_fuse_silu_and_mul_w2())

    def test_hybrid_nvfp4_draft_experts_skip_trtllm_off_sm100(self):
        """With a non-Marlin MoE runner, the MXFP4 draft experts of an NVFP4 checkpoint
        on SM90/SM120 must not take the TRT-LLM method, whose cubins are SM100-only;
        the server then failed at draft graph capture. The worker's own GPU decides,
        not device 0 (a Hopper GPU here)."""
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.srt.layers.quantization import (
            fp8,
            modelopt_quant,
            mxfp4_flashinfer_cutlass_moe,
        )
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            Mxfp4FlashinferTrtllmMoEMethod,
        )
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            Mxfp4MarlinMoEMethod,
        )
        from sglang.test.test_utils import published_topology

        config = modelopt_quant.HybridFp8NvFp4Config(
            fp8.Fp8Config(is_fp4_experts=True),
            modelopt_quant.ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                group_size=16,
                exclude_modules=["stages.*"],
            ),
        )
        layer = FusedMoE.__new__(FusedMoE)
        layer.intermediate_size_per_partition = 256
        layer.use_flashinfer_trtllm_moe = False
        capabilities = {"sm90": (9, 0), "sm100": (10, 0), "sm120": (12, 0)}
        # The CUTLASS method needs FlashInfer at construction, so it is stubbed on CPU.
        with (
            published_topology(moe_runner_backend="flashinfer_cutlass"),
            mock.patch.object(
                modelopt_quant,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=True, is_sm120=False),
            ),
            mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
            mock.patch.object(
                modelopt_quant, "_worker_device_capability"
            ) as worker_capability,
            mock.patch.object(
                mxfp4_flashinfer_cutlass_moe, "Mxfp4FlashinferCutlassMoEMethod"
            ) as cutlass,
        ):
            initialize_moe_config()
            for arch in ("sm90", "sm120", "sm100"):
                with self.subTest(arch=arch):
                    worker_capability.return_value = capabilities[arch]
                    method = config.get_quant_method(layer, "stages.0.mlp.experts")
                    if arch == "sm100":
                        self.assertIsInstance(method, Mxfp4FlashinferTrtllmMoEMethod)
                    else:
                        self.assertIs(method, cutlass.return_value)
            # 576 per rank (TP4 without EP) breaks CUTLASS's 128 alignment.
            layer.intermediate_size_per_partition = 576
            for arch in ("sm90", "sm120"):
                with self.subTest(arch=arch, width=576):
                    worker_capability.return_value = capabilities[arch]
                    method = config.get_quant_method(layer, "stages.0.mlp.experts")
                    self.assertIsInstance(method, Mxfp4MarlinMoEMethod)
            # A TRT-LLM-configured FusedMoE pads 192 to 256 before create_weights,
            # which CUTLASS accepts.
            layer.intermediate_size_per_partition = 192
            layer.use_flashinfer_trtllm_moe = True
            worker_capability.return_value = capabilities["sm120"]
            method = config.get_quant_method(layer, "stages.0.mlp.experts")
            self.assertIs(method, cutlass.return_value)

    def test_cutlass_prescales_top1_router_weights(self):
        """Llama 4's router weight belongs on the MoE input. The CUTLASS runner
        scales each token's hidden states by its top-1 weight and passes unit
        final scales, so the weight is applied once and before the experts."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            _prescale_router_weight_on_input,
        )

        hidden = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
        weights = torch.tensor([[0.5], [2.0], [0.25]], dtype=torch.float32)
        ids = torch.tensor([[1], [0], [3]], dtype=torch.int32)
        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(weights, ids, torch.zeros(3, NUM_EXPERTS)),
        )
        config = SimpleNamespace(apply_router_weight_on_input=True)

        out = _prescale_router_weight_on_input(dispatch_output, config)

        torch.testing.assert_close(out.hidden_states, hidden * weights.to(hidden.dtype))
        self.assertEqual(out.topk_output.topk_weights.dtype, torch.float32)
        torch.testing.assert_close(
            out.topk_output.topk_weights, torch.ones_like(weights)
        )
        self.assertIs(out.topk_output.topk_ids, ids)

    def test_materialized_router_weights_reach_fp8_and_bf16_routed_kernels(self):
        """Materialized custom weights must not be sent to a logits router or normalized again."""
        from sglang.srt.layers.moe import topk as topk_module
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as kernels
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
        from sglang.srt.runtime_context import get_parallel

        logits = torch.tensor([[0.0, 1.0, -2.0, 2.0]])
        ids = torch.tensor([[3, 1]], dtype=torch.int32)
        routed_scale = 2.5
        weights = torch.sigmoid(logits).gather(1, ids.long())
        weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
        hidden = torch.zeros((1, 4), dtype=torch.bfloat16)
        config = MoeRunnerConfig(
            top_k=2,
            activation="silu",
            num_local_experts=4,
            num_fused_shared_experts=0,
            intermediate_size_per_partition=128,
            routed_scaling_factor=routed_scale,
        )
        expected = (ids.float() * weights).sum(dim=-1, keepdim=True).expand_as(hidden)
        fake_flashinfer = ModuleType("flashinfer.fused_moe")
        fake_flashinfer.Fp8QuantizationType = SimpleNamespace(MxFp8=1, DeepSeekFp8=0)
        fake_core = ModuleType("flashinfer.fused_moe.core")
        fake_core.ActivationType = SimpleNamespace(
            Swiglu=SimpleNamespace(value=0),
            Geglu=SimpleNamespace(value=1),
            Situ=SimpleNamespace(value=2),
        )

        def routed_result(kwargs):
            self.assertEqual(kwargs["routing_method_type"], RoutingMethodType.TopK)
            routing = kwargs["topk_ids"]
            if isinstance(routing, tuple):
                seen_ids, seen_weights = routing
            else:
                seen_ids, seen_weights = routing, kwargs["topk_weights"]
            torch.testing.assert_close(seen_ids, ids)
            torch.testing.assert_close(seen_weights, weights)
            return (
                (seen_ids.float() * seen_weights)
                .sum(dim=-1, keepdim=True)
                .expand_as(hidden)
                .to(hidden.dtype)
            )

        def fp8_kernel(**kwargs):
            kwargs["output"].copy_(routed_result(kwargs))

        def bf16_kernel(**kwargs):
            return routed_result(kwargs)

        fake_flashinfer.trtllm_bf16_routed_moe = bf16_kernel
        common = dict(
            w13_weight=torch.zeros((4, 256, 4)),
            w2_weight=torch.zeros((4, 4, 128)),
            global_num_experts=4,
            local_num_experts=4,
            local_expert_offset=0,
            routing_method_type=None,
            intermediate_size=128,
        )
        quant_info = SimpleNamespace(
            **common,
            block_quant=True,
            use_mxfp8=False,
            weight_block_k=128,
            w13_weight_scale_inv=torch.ones((4, 2, 1)),
            w2_weight_scale_inv=torch.ones((4, 1, 1)),
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            activation_type=None,
        )
        bf16_info = kernels.FlashInferTrtllmBf16MoeQuantInfo(
            gemm1_weights=common["w13_weight"],
            gemm2_weights=common["w2_weight"],
            global_num_experts=4,
            local_expert_offset=0,
        )
        with (
            get_parallel().override(tp_group=None),
            mock.patch.dict(
                sys.modules,
                {
                    "flashinfer.fused_moe": fake_flashinfer,
                    "flashinfer.fused_moe.core": fake_core,
                },
            ),
            mock.patch.object(kernels, "is_allocation_symmetric", return_value=False),
            mock.patch.object(kernels, "trtllm_moe_enable_pdl", return_value=False),
            mock.patch.object(
                kernels,
                "per_token_group_quant_fp8",
                return_value=(hidden, torch.ones((1, 1))),
            ),
            mock.patch.object(
                kernels, "trtllm_fp8_block_scale_routed_moe_out_wrapper", fp8_kernel
            ),
        ):
            for method_type, kernel, info in (
                (
                    Fp8MoEMethod,
                    kernels.fused_experts_none_to_flashinfer_trtllm_fp8,
                    quant_info,
                ),
                (
                    UnquantizedFusedMoEMethod,
                    kernels.fused_experts_none_to_flashinfer_trtllm_bf16,
                    bf16_info,
                ),
            ):
                with self.subTest(method=method_type.__name__):
                    fold_scale = _fuses_routed_scaling_factor_in_topk(
                        object.__new__(method_type), MoeRunnerBackend.FLASHINFER_TRTLLM
                    )
                    produced_weights, produced_ids = (
                        topk_module.biased_grouped_topk_impl.__wrapped__(
                            hidden,
                            logits,
                            torch.zeros(4),
                            topk=2,
                            renormalize=True,
                            num_expert_group=1,
                            topk_group=1,
                            routed_scaling_factor=routed_scale,
                            apply_routed_scaling_factor_on_output=fold_scale,
                        )
                    )
                    dispatch = StandardDispatchOutput(
                        hidden,
                        None,
                        StandardTopKOutput(
                            produced_weights, produced_ids.to(torch.int32), None
                        ),
                    )
                    output = kernel(dispatch, info, config)
                    torch.testing.assert_close(
                        output.hidden_states, expected.to(hidden.dtype)
                    )


if __name__ == "__main__":
    unittest.main()
