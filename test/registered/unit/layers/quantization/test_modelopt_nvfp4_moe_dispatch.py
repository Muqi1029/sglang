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

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

# Import modelopt_quant before flashinfer_trtllm (see
# test_modelopt_nvfp4_moe_scales.py for the circular-import reason).
# isort: off
from sglang.srt.layers.quantization import fp4_utils, modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
from sglang.srt.layers.moe.fused_moe_triton.layer import (
    _fuses_routed_scaling_factor_in_topk,
)
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
    FlashInferTrtllmFp4MoeQuantInfo,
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


def _trtllm_prepared_layer() -> SimpleNamespace:
    """A layer as align_fp4_moe_weights_for_flashinfer_trtllm leaves it: packed FP4
    weights, FP8 block scales and the TRT-LLM output scalars, incl. g1_scale_c."""

    def p(t: torch.Tensor) -> torch.nn.Parameter:
        return torch.nn.Parameter(t, requires_grad=False)

    return SimpleNamespace(
        w13_weight=p(
            torch.zeros(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8)
        ),
        w2_weight=p(
            torch.zeros(NUM_EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8)
        ),
        w13_weight_scale=p(
            torch.zeros(
                NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 16, dtype=torch.float8_e4m3fn
            )
        ),
        w2_weight_scale=p(
            torch.zeros(
                NUM_EXPERTS, HIDDEN, INTERMEDIATE // 16, dtype=torch.float8_e4m3fn
            )
        ),
        g1_scale_c=p(torch.full((NUM_EXPERTS,), 0.25, dtype=torch.float32)),
        g1_alphas=p(torch.full((NUM_EXPERTS,), 0.5, dtype=torch.float32)),
        g2_alphas=p(torch.full((NUM_EXPERTS,), 0.75, dtype=torch.float32)),
        w13_input_scale_quant=torch.tensor(2.0, dtype=torch.float32),
        num_experts=NUM_EXPERTS,
        num_local_experts=NUM_EXPERTS,
        moe_ep_rank=0,
        intermediate_size_per_partition=INTERMEDIATE,
        # The weight alignment sets this; HIDDEN needs no padding.
        trtllm_padded_hidden_size=HIDDEN,
        # FusedMoE.__init__ sets this; apply() reads it to reject the fused
        # fallback for MegaMoE experts.
        _mega_moe_nvfp4=False,
    )


@contextmanager
def _live_backend(backend: MoeRunnerBackend):
    """The process-wide MoE runner backend, as the method sees it."""
    with mock.patch.object(
        modelopt_quant, "get_moe_runner_backend", return_value=backend
    ):
        yield


def _method_set_up_for(backend: MoeRunnerBackend) -> ModelOptNvFp4FusedMoEMethod:
    """A method constructed and given its runner while ``backend`` was the live one."""
    with (
        _live_backend(backend),
        mock.patch.object(
            modelopt_quant,
            "get_platform",
            return_value=SimpleNamespace(is_blackwell=True),
        ),
        mock.patch.object(modelopt_quant, "is_cuda", return_value=False),
        # The backends here are passed explicitly.
        mock.patch.object(
            modelopt_quant, "is_moe_runner_backend_explicit", return_value=True
        ),
    ):
        method = ModelOptNvFp4FusedMoEMethod(
            SimpleNamespace(use_per_token_activation=False, is_w4a16=False)
        )
        method.create_moe_runner(
            SimpleNamespace(),
            MoeRunnerConfig(
                num_experts=NUM_EXPERTS,
                num_local_experts=NUM_EXPERTS,
                hidden_size=HIDDEN,
                intermediate_size_per_partition=INTERMEDIATE,
                activation="silu",
                is_gated=True,
            ),
        )
    method.runner = _Runner()
    return method


class TestNvFp4MoeDispatch(CustomTestCase):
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
                        SimpleNamespace(
                            use_per_token_activation=False, is_w4a16=False
                        )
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
                layer = _trtllm_prepared_layer()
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

    def test_routed_trtllm_takes_the_trtllm_path(self):
        for backend in (
            MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED,
            MoeRunnerBackend.FLASHINFER_TRTLLM,
        ):
            with self.subTest(backend=backend.value):
                method = _method_set_up_for(backend)
                layer = _trtllm_prepared_layer()
                dispatch_output = object()

                with _live_backend(backend):
                    out = method.apply(layer, dispatch_output)

                self.assertEqual(out, "combine-input")
                ((seen_dispatch, quant_info),) = method.runner.calls
                self.assertIs(seen_dispatch, dispatch_output)
                self.assertIsInstance(quant_info, FlashInferTrtllmFp4MoeQuantInfo)
                self.assertEqual(
                    quant_info.g1_scale_c.data_ptr(), layer.g1_scale_c.data_ptr()
                )
                self.assertEqual(
                    quant_info.g1_alphas.data_ptr(), layer.g1_alphas.data_ptr()
                )
                self.assertEqual(quant_info.local_num_experts, NUM_EXPERTS)
                self.assertEqual(
                    quant_info.intermediate_size_per_partition, INTERMEDIATE
                )

    def test_cutlass_takes_router_weights_on_input(self):
        """Llama 4 applies its top-1 router weight to the MoE input. The FlashInfer
        CUTLASS runner pre-scales the hidden states for that (#35504; it still
        rejects activations quantized before dispatch), so apply() must hand
        such a layer to the runner rather than reject it."""
        method = _method_set_up_for(MoeRunnerBackend.FLASHINFER_CUTLASS)
        method.moe_runner_config.apply_router_weight_on_input = True
        layer = _trtllm_prepared_layer()
        layer._cutlass_swiglu_params = (None, None, None)
        layer.w13_blockscale_swizzled = layer.w13_weight_scale
        layer.w2_blockscale_swizzled = layer.w2_weight_scale
        layer.w2_input_scale_quant = torch.tensor(2.0, dtype=torch.float32)
        dispatch_output = object()

        with _live_backend(MoeRunnerBackend.AUTO):
            out = method.apply(layer, dispatch_output)

        self.assertEqual(out, "combine-input")
        ((seen_dispatch, quant_info),) = method.runner.calls
        self.assertIs(seen_dispatch, dispatch_output)
        self.assertEqual(quant_info.quant_type, "fp4")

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

    def test_dispatch_follows_the_backend_the_runner_was_created_for(self):
        method = _method_set_up_for(MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED)
        for live in (
            MoeRunnerBackend.AUTO,
            MoeRunnerBackend.FLASHINFER_CUTLASS,
            MoeRunnerBackend.FLASHINFER_CUTEDSL,
        ):
            with self.subTest(live=live.value):
                method.runner = _Runner()

                with _live_backend(live):
                    method.apply(_trtllm_prepared_layer(), object())

                ((_, quant_info),) = method.runner.calls
                self.assertIsInstance(quant_info, FlashInferTrtllmFp4MoeQuantInfo)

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

    def test_fp8_default_routing_policy_keeps_zero_enum(self):
        """The native softmax selector's zero value must not select grouped sigmoid routing."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as kernels
        from sglang.srt.layers.quantization import fp8

        method = object.__new__(fp8.Fp8MoEMethod)
        method.is_fp4_expert = False
        method.block_quant = True
        method.quant_config = SimpleNamespace(
            use_mxfp8=False, weight_block_size=[128, 128]
        )
        method.moe_runner_config = MoeRunnerConfig(activation="silu")
        method.runner = SimpleNamespace(
            runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
            run=lambda dispatch, quant_info: quant_info.routing_method_type,
        )
        layer = SimpleNamespace(
            num_experts=4,
            num_local_experts=4,
            moe_ep_rank=0,
            w13_weight=torch.zeros((4, 256, 4)),
            w2_weight=torch.zeros((4, 4, 128)),
            w13_weight_scale_inv=torch.ones((4, 2, 1)),
            w2_weight_scale_inv=torch.ones((4, 1, 1)),
            _flashinfer_trtllm_gemm1_alpha=None,
            _flashinfer_trtllm_gemm1_beta=None,
            _flashinfer_trtllm_gemm1_clamp_limit=None,
        )
        with (
            mock.patch.object(fp8, "use_intel_amx_backend", return_value=False),
            mock.patch.object(fp8, "is_xpu", return_value=False),
            mock.patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.FLASHINFER_TRTLLM,
            ),
            mock.patch.object(kernels, "get_activation_type", return_value=0),
        ):
            for policy, expected in (
                (RoutingMethodType.Default, 0),
                (RoutingMethodType.Renormalize, 1),
                (None, 2),
            ):
                with self.subTest(policy=policy):
                    layer.routing_method_type = method.get_moe_routing_method_type(
                        layer, policy
                    )
                    self.assertEqual(
                        method.apply(
                            layer, SimpleNamespace(hidden_states=torch.zeros((1, 4)))
                        ),
                        expected,
                    )

    def test_missing_trtllm_prep_names_the_missing_field(self):
        method = _method_set_up_for(MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED)
        layer = _trtllm_prepared_layer()
        del layer.g1_scale_c

        with _live_backend(MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED):
            with self.assertRaises(AttributeError) as ctx:
                method.apply(layer, object())

        self.assertIn("g1_scale_c", str(ctx.exception))
        self.assertEqual(method.runner.calls, [])


if __name__ == "__main__":
    unittest.main()
