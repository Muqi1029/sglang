"""Ada (SM89) / Hopper (SM90) Humming NVFP4 KV cache & FlashInfer FA2 tests."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import NVFP4KVCacheMethod
from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import (
    is_flashinfer_available,
    is_sm89_supported,
    is_sm90_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    MockModelRunner,
    TinyModelConfig,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_HAS_HUMMING = find_spec("humming") is not None
_IS_ADA_OR_HOPPER = is_sm89_supported() or is_sm90_supported()


def _sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    sm_scale: float,
) -> torch.Tensor:
    """Reference attention for one sequence: q [sq, hq, d], k/v [sk, hk, d]."""
    sq, hq, _ = q.shape
    sk, hk, _ = k.shape
    rep = hq // hk
    kr = k.repeat_interleave(rep, dim=1)
    vr = v.repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), kr.float()) * sm_scale
    if causal:
        prefix = sk - sq
        row = torch.arange(sq, device=q.device)[:, None] + prefix
        col = torch.arange(sk, device=q.device)[None, :]
        scores = scores.masked_fill(col > row, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, vr.float()).to(q.dtype)


def _dequant_pool_slots(
    pool,
    layer_id: int,
    slots: torch.Tensor,
    k_scale: float,
    v_scale: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_fp4, v_fp4, k_sf, v_sf = pool.get_raw_kv_buffer(layer_id)
    k_deq = NVFP4KVQuantizeUtil.dequantize(
        k_fp4[slots], k_sf[slots], k_scale, dtype=dtype
    )
    v_deq = NVFP4KVQuantizeUtil.dequantize(
        v_fp4[slots], v_sf[slots], v_scale, dtype=dtype
    )
    return k_deq, v_deq


class _NVFP4MockModelRunner(MockModelRunner):
    """MockModelRunner wired with an NVFP4 MHA or HybridLinear KV pool."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        max_batch_size: int,
        max_context_len: int,
        dtype: torch.dtype = torch.bfloat16,
        disable_cuda_graph: bool = True,
        hybrid_layer_ids: list[int] | None = None,
        layer_scales: dict[int, tuple[float, float]] | None = None,
    ):
        case = DenseAttentionCase(
            name="nvfp4_humming_flashinfer",
            backend="flashinfer",
            forward_mode=ForwardMode.EXTEND,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            page_size=page_size,
            prefix_lens=(0,) * max_batch_size,
            extend_lens=(1,) * max_batch_size,
        )
        model_config = TinyModelConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=num_heads * head_dim,
            context_len=max_context_len,
        )
        super().__init__(
            case=case,
            model_config=model_config,
            dtype=dtype,
            device="cuda",
            max_context_len=max_context_len,
            head_dim=head_dim,
            disable_cuda_graph=disable_cuda_graph,
            runner_batch_size=max_batch_size,
        )
        self.kv_cache_dtype = torch.float4_e2m1fn_x2
        self.kv_cache_dtype_str = "nvfp4"

        num_layers = len(hybrid_layer_ids) if hybrid_layer_ids is not None else 1
        quant_method = NVFP4KVCacheMethod(
            num_layers=num_layers, device="cuda", page_size=page_size
        )
        quant_method.configure_attention_backends("flashinfer", "flashinfer")
        if layer_scales:
            attn_layers = [
                SimpleNamespace(
                    attn=SimpleNamespace(
                        layer_id=lid,
                        k_scale=torch.tensor(ks, dtype=torch.float32),
                        v_scale=torch.tensor(vs, dtype=torch.float32),
                    )
                )
                for lid, (ks, vs) in layer_scales.items()
            ]
            quant_method.load_scales_from_model(SimpleNamespace(layers=attn_layers))

        max_token_loc = page_size + max_batch_size * max_context_len
        pool_size = max_token_loc + page_size
        if hybrid_layer_ids is not None:
            self.token_to_kv_pool = HybridLinearKVPool(
                size=pool_size,
                page_size=page_size,
                dtype=torch.float4_e2m1fn_x2,
                head_num=num_kv_heads,
                head_dim=head_dim,
                full_attention_layer_ids=hybrid_layer_ids,
                device="cuda",
                mamba_pool=None,
                enable_memory_saver=False,
                quant_method=quant_method,
            )
        else:
            self.token_to_kv_pool = MHATokenToKVPool(
                size=pool_size,
                page_size=page_size,
                dtype=torch.float4_e2m1fn_x2,
                head_num=num_kv_heads,
                head_dim=head_dim,
                layer_num=1,
                device="cuda",
                enable_memory_saver=False,
                enable_alt_stream=False,
                quant_method=quant_method,
            )
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=page_size,
            get_kvcache=lambda: self.token_to_kv_pool,
            hands_out_virtual_ids=False,
            state_id_spaces=lambda: {},
            request_id_spaces=lambda: {},
        )
        self.init_runner_ids()


def _make_batch(
    runner: _NVFP4MockModelRunner,
    *,
    forward_mode: ForwardMode,
    req_slots: list[list[int]],
    prefix_lens: list[int] | None = None,
    extend_lens: list[int] | None = None,
) -> ForwardBatch:
    bs = len(req_slots)
    device = "cuda"
    req_pool_indices = torch.arange(bs, dtype=torch.int32, device=device)
    seq_lens = [len(slots) for slots in req_slots]
    out_cache_locs: list[int] = []
    positions: list[int] = []

    for req_idx, slots in enumerate(req_slots):
        runner.req_to_token_pool.req_to_token[req_idx, : len(slots)] = torch.tensor(
            slots, dtype=torch.int32, device=device
        )
        if forward_mode.is_decode():
            positions.append(len(slots) - 1)
            out_cache_locs.append(slots[-1])
        else:
            assert prefix_lens is not None and extend_lens is not None
            pref = prefix_lens[req_idx]
            ext = extend_lens[req_idx]
            for offset in range(ext):
                positions.append(pref + offset)
                out_cache_locs.append(slots[pref + offset])

    batch = ForwardBatch(
        forward_mode=forward_mode,
        batch_size=bs,
        input_ids=torch.arange(len(out_cache_locs), dtype=torch.int64, device=device),
        req_pool_indices=req_pool_indices,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32, device="cpu"),
        out_cache_loc=torch.tensor(out_cache_locs, dtype=torch.int64, device=device),
        seq_lens_sum=sum(seq_lens),
        positions=torch.tensor(positions, dtype=torch.int64, device=device),
    )
    runner.runner_ids.bind_own_plan(batch)
    if forward_mode.is_extend():
        assert prefix_lens is not None and extend_lens is not None
        batch.extend_prefix_lens = torch.tensor(
            prefix_lens, dtype=torch.int32, device=device
        )
        batch.extend_prefix_lens_cpu = list(prefix_lens)
        batch.extend_seq_lens = torch.tensor(
            extend_lens, dtype=torch.int32, device=device
        )
        batch.extend_seq_lens_cpu = list(extend_lens)
        batch.extend_num_tokens = sum(extend_lens)
    return batch


@unittest.skipUnless(
    torch.cuda.is_available() and _IS_ADA_OR_HOPPER and _HAS_HUMMING,
    "Requires Ada (SM89) or Hopper (SM90) GPU with humming-kernels installed",
)
class TestHummingNVFP4KVQuantizeUtil(CustomTestCase):
    @torch.inference_mode()
    def test_quantize_dequantize_roundtrip_and_flashinfer_parity(self):
        import flashinfer

        torch.manual_seed(123)
        for dtype in (torch.bfloat16, torch.float16):
            # Include head_dim=48 with odd b*m=3 to exercise the non-32-aligned
            # nibble pack/unpack fallback alongside standard head_dims.
            for b, m, d in [(3, 1, 48), (4, 4, 64), (5, 4, 128), (8, 4, 256)]:
                x = torch.randn(b, m, d, dtype=dtype, device="cuda") * 4.0
                calibrated = float(x.abs().max().item() / (6.0 * 448.0))
                for gs in (1.0, calibrated):
                    with self.subTest(dtype=dtype, shape=(b, m, d), global_scale=gs):
                        gs_t = torch.tensor([gs], dtype=torch.float32, device="cuda")
                        fp4, scales, gs_out = NVFP4KVQuantizeUtil.quantize(x, gs_t)
                        self.assertEqual(fp4.shape, (b, m, d // 2))
                        self.assertEqual(fp4.dtype, torch.uint8)
                        self.assertEqual(scales.shape, (b, m, d // 16))
                        self.assertEqual(scales.dtype, torch.float8_e4m3fn)
                        self.assertTrue(torch.equal(gs_out, gs_t))

                        deq_humming = NVFP4KVQuantizeUtil.dequantize(
                            fp4, scales, gs_t, dtype=dtype
                        )
                        deq_fi = flashinfer.nvfp4_kv_dequantize(
                            fp4.reshape(b * m, d // 2),
                            scales.view(torch.uint8).reshape(b * m, d // 16),
                            gs_t,
                            output_dtype=dtype,
                        ).reshape(b, m, d)
                        torch.testing.assert_close(deq_humming, deq_fi, rtol=0, atol=0)

                        rel_err = (
                            (deq_humming.float() - x.float()).norm() / x.float().norm()
                        ).item()
                        self.assertLess(rel_err, 0.14)

    @torch.inference_mode()
    def test_edge_cases_and_cuda_graph_capture(self):
        gs = torch.tensor([1.0], dtype=torch.float32, device="cuda")

        # Empty tensor
        empty = torch.empty((0, 4, 128), dtype=torch.bfloat16, device="cuda")
        fp4_e, sf_e, _ = NVFP4KVQuantizeUtil.quantize(empty, gs)
        self.assertEqual(fp4_e.shape, (0, 4, 64))
        self.assertEqual(sf_e.shape, (0, 4, 8))
        deq_e = NVFP4KVQuantizeUtil.dequantize(fp4_e, sf_e, gs, dtype=torch.bfloat16)
        self.assertEqual(deq_e.shape, (0, 4, 128))

        # All-zeros, huge outliers (> 6 * 448), and tiny values must produce no NaN/Inf
        for label, tensor in (
            ("zeros", torch.zeros((2, 4, 256), dtype=torch.bfloat16, device="cuda")),
            (
                "huge",
                torch.full((2, 4, 256), 5000.0, dtype=torch.bfloat16, device="cuda"),
            ),
            (
                "tiny",
                torch.full((2, 4, 256), 1e-6, dtype=torch.bfloat16, device="cuda"),
            ),
        ):
            with self.subTest(case=label):
                fp4, sf, _ = NVFP4KVQuantizeUtil.quantize(tensor, gs)
                deq = NVFP4KVQuantizeUtil.dequantize(fp4, sf, gs, dtype=torch.bfloat16)
                self.assertFalse(torch.isnan(deq).any().item())
                self.assertFalse(torch.isinf(deq).any().item())

        # CUDA Graph capture & replay matches eager bit-for-bit
        torch.manual_seed(7)
        x = torch.randn((4, 4, 256), dtype=torch.bfloat16, device="cuda")
        ref_fp4, ref_sf, _ = NVFP4KVQuantizeUtil.quantize(x, gs)

        x_buf = x.clone()
        # Warmup before capture
        _ = NVFP4KVQuantizeUtil.quantize(x_buf, gs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_fp4, cg_sf, _ = NVFP4KVQuantizeUtil.quantize(x_buf, gs)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_fp4, ref_fp4))
        self.assertTrue(torch.equal(cg_sf.view(torch.uint8), ref_sf.view(torch.uint8)))


@unittest.skipUnless(
    torch.cuda.is_available()
    and _IS_ADA_OR_HOPPER
    and _HAS_HUMMING
    and is_flashinfer_available(),
    "Requires Ada/Hopper GPU, humming-kernels, and flashinfer",
)
class TestFlashInferNativeNVFP4Backend(CustomTestCase):
    @torch.inference_mode()
    def test_mha_pool_extend_merge_decode_and_cuda_graph(self):
        torch.manual_seed(42)
        num_heads, num_kv_heads, head_dim = 24, 4, 256
        dtype = torch.bfloat16
        sm_scale = head_dim**-0.5

        for page_size in (1, 16):
            with self.subTest(page_size=page_size):
                k_scale = 0.0125
                v_scale = 0.00625
                runner = _NVFP4MockModelRunner(
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    page_size=page_size,
                    max_batch_size=2,
                    max_context_len=128,
                    dtype=dtype,
                    disable_cuda_graph=False,
                    layer_scales={0: (k_scale, v_scale)},
                )
                try:
                    backend = FlashInferAttnBackend(runner)
                    self.assertTrue(backend.prefill_uses_native_fp4)
                    self.assertTrue(backend.decode_uses_native_fp4)
                    self.assertFalse(backend.prefill_uses_dequant_workspace)
                    self.assertFalse(backend.decode_uses_dequant_workspace)
                    self.assertEqual(backend.flashinfer_kv_cache_dtype, torch.uint8)
                    self.assertTrue(backend.decode_use_tensor_cores)
                    self.assertIsNone(runner.token_to_kv_pool.dq_k_buffer)
                    self.assertIsNone(runner.token_to_kv_pool.native_k_scale_buffer)
                    self.assertIsNotNone(backend.prefill_cp_unsupported_reason())

                    layer = RadixAttention(
                        num_heads=num_heads,
                        head_dim=head_dim,
                        scaling=sm_scale,
                        num_kv_heads=num_kv_heads,
                        layer_id=0,
                    )

                    # Non-contiguous physical slots starting past the padding page.
                    base = page_size + 3
                    req0_p1 = list(range(base, base + 19))
                    req1_p1 = list(range(base + 40, base + 65))

                    # 1) Ragged extend without prefix (bs=2, lens=[19, 25])
                    b1 = _make_batch(
                        runner,
                        forward_mode=ForwardMode.EXTEND,
                        req_slots=[req0_p1, req1_p1],
                        prefix_lens=[0, 0],
                        extend_lens=[19, 25],
                    )
                    backend.init_forward_metadata(b1)
                    self.assertTrue(backend.forward_metadata.use_ragged)
                    self.assertTrue(backend.forward_metadata.extend_no_prefix)

                    q1 = torch.randn(
                        44, num_heads, head_dim, dtype=dtype, device="cuda"
                    )
                    k1 = (
                        torch.randn(
                            44, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 4.0
                    )
                    v1 = (
                        torch.randn(
                            44, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 2.0
                    )
                    out1 = backend.forward_extend(q1, k1, v1, layer, b1).view(
                        44, num_heads, head_dim
                    )
                    ref1_0 = _sdpa_reference(
                        q1[:19], k1[:19], v1[:19], causal=True, sm_scale=sm_scale
                    )
                    ref1_1 = _sdpa_reference(
                        q1[19:], k1[19:], v1[19:], causal=True, sm_scale=sm_scale
                    )
                    ref1 = torch.cat([ref1_0, ref1_1], dim=0)
                    rel1 = (
                        (out1.float() - ref1.float()).norm() / ref1.float().norm()
                    ).item()
                    self.assertLess(rel1, 1e-2)

                    # 2) Ragged + paged native NVFP4 merge extend with cached prefix
                    req0_ext = list(range(base + 19, base + 26))  # +7
                    req1_ext = list(range(base + 65, base + 70))  # +5
                    req0_p2 = req0_p1 + req0_ext
                    req1_p2 = req1_p1 + req1_ext
                    b2 = _make_batch(
                        runner,
                        forward_mode=ForwardMode.EXTEND,
                        req_slots=[req0_p2, req1_p2],
                        prefix_lens=[19, 25],
                        extend_lens=[7, 5],
                    )
                    backend.init_forward_metadata(b2)
                    self.assertTrue(backend.forward_metadata.use_ragged)
                    self.assertFalse(backend.forward_metadata.extend_no_prefix)

                    q2 = torch.randn(
                        12, num_heads, head_dim, dtype=dtype, device="cuda"
                    )
                    k2 = (
                        torch.randn(
                            12, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 4.0
                    )
                    v2 = (
                        torch.randn(
                            12, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 2.0
                    )
                    out2 = backend.forward_extend(q2, k2, v2, layer, b2).view(
                        12, num_heads, head_dim
                    )
                    k_pre0, v_pre0 = _dequant_pool_slots(
                        runner.token_to_kv_pool,
                        0,
                        torch.tensor(req0_p1, device="cuda"),
                        k_scale,
                        v_scale,
                        dtype,
                    )
                    k_pre1, v_pre1 = _dequant_pool_slots(
                        runner.token_to_kv_pool,
                        0,
                        torch.tensor(req1_p1, device="cuda"),
                        k_scale,
                        v_scale,
                        dtype,
                    )
                    ref2_0 = _sdpa_reference(
                        q2[:7],
                        torch.cat([k_pre0, k2[:7]], dim=0),
                        torch.cat([v_pre0, v2[:7]], dim=0),
                        causal=True,
                        sm_scale=sm_scale,
                    )
                    ref2_1 = _sdpa_reference(
                        q2[7:],
                        torch.cat([k_pre1, k2[7:]], dim=0),
                        torch.cat([v_pre1, v2[7:]], dim=0),
                        causal=True,
                        sm_scale=sm_scale,
                    )
                    ref2 = torch.cat([ref2_0, ref2_1], dim=0)
                    rel2 = (
                        (out2.float() - ref2.float()).norm() / ref2.float().norm()
                    ).item()
                    self.assertLess(rel2, 2e-2)

                    # 3) Non-ragged paged native NVFP4 extend (use_ragged=False)
                    with envs.SGLANG_FLASHINFER_USE_PAGED.override(True):
                        backend_paged = FlashInferAttnBackend(runner)
                        req0_p3 = req0_p2 + list(range(base + 26, base + 30))  # +4
                        req1_p3 = req1_p2 + list(range(base + 70, base + 73))  # +3
                        b3 = _make_batch(
                            runner,
                            forward_mode=ForwardMode.EXTEND,
                            req_slots=[req0_p3, req1_p3],
                            prefix_lens=[26, 30],
                            extend_lens=[4, 3],
                        )
                        backend_paged.init_forward_metadata(b3)
                        self.assertFalse(backend_paged.forward_metadata.use_ragged)
                        q3 = torch.randn(
                            7, num_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        k3 = (
                            torch.randn(
                                7, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                            )
                            * 4.0
                        )
                        v3 = (
                            torch.randn(
                                7, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                            )
                            * 2.0
                        )
                        out3 = backend_paged.forward_extend(q3, k3, v3, layer, b3).view(
                            7, num_heads, head_dim
                        )
                        k_all0, v_all0 = _dequant_pool_slots(
                            runner.token_to_kv_pool,
                            0,
                            torch.tensor(req0_p3, device="cuda"),
                            k_scale,
                            v_scale,
                            dtype,
                        )
                        k_all1, v_all1 = _dequant_pool_slots(
                            runner.token_to_kv_pool,
                            0,
                            torch.tensor(req1_p3, device="cuda"),
                            k_scale,
                            v_scale,
                            dtype,
                        )
                        ref3 = torch.cat(
                            [
                                _sdpa_reference(
                                    q3[:4],
                                    k_all0,
                                    v_all0,
                                    causal=True,
                                    sm_scale=sm_scale,
                                ),
                                _sdpa_reference(
                                    q3[4:],
                                    k_all1,
                                    v_all1,
                                    causal=True,
                                    sm_scale=sm_scale,
                                ),
                            ],
                            dim=0,
                        )
                        rel3 = (
                            (out3.float() - ref3.float()).norm() / ref3.float().norm()
                        ).item()
                        self.assertLess(rel3, 2e-2)

                    # 4) Eager native NVFP4 decode
                    req0_d1 = req0_p3 + [base + 30]
                    req1_d1 = req1_p3 + [base + 73]
                    bd1 = _make_batch(
                        runner,
                        forward_mode=ForwardMode.DECODE,
                        req_slots=[req0_d1, req1_d1],
                    )
                    backend.init_forward_metadata(bd1)
                    qd1 = torch.randn(
                        2, num_heads, head_dim, dtype=dtype, device="cuda"
                    )
                    kd1 = (
                        torch.randn(
                            2, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 4.0
                    )
                    vd1 = (
                        torch.randn(
                            2, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 2.0
                    )
                    out_d1 = backend.forward_decode(qd1, kd1, vd1, layer, bd1).view(
                        2, num_heads, head_dim
                    )
                    kd_all0, vd_all0 = _dequant_pool_slots(
                        runner.token_to_kv_pool,
                        0,
                        torch.tensor(req0_d1, device="cuda"),
                        k_scale,
                        v_scale,
                        dtype,
                    )
                    kd_all1, vd_all1 = _dequant_pool_slots(
                        runner.token_to_kv_pool,
                        0,
                        torch.tensor(req1_d1, device="cuda"),
                        k_scale,
                        v_scale,
                        dtype,
                    )
                    ref_d1 = torch.cat(
                        [
                            _sdpa_reference(
                                qd1[0:1],
                                kd_all0,
                                vd_all0,
                                causal=False,
                                sm_scale=sm_scale,
                            ),
                            _sdpa_reference(
                                qd1[1:2],
                                kd_all1,
                                vd_all1,
                                causal=False,
                                sm_scale=sm_scale,
                            ),
                        ],
                        dim=0,
                    )
                    rel_d1 = (
                        (out_d1.float() - ref_d1.float()).norm() / ref_d1.float().norm()
                    ).item()
                    self.assertLess(rel_d1, 2e-2)

                    # 5) CUDA Graph decode capture & replay (with fast_decode_plan)
                    backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)
                    q_cg = torch.randn(
                        2, num_heads, head_dim, dtype=dtype, device="cuda"
                    )
                    k_cg = (
                        torch.randn(
                            2, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 4.0
                    )
                    v_cg = (
                        torch.randn(
                            2, num_kv_heads, head_dim, dtype=dtype, device="cuda"
                        )
                        * 2.0
                    )
                    req0_cap = req0_d1 + [base + 31]
                    req1_cap = req1_d1 + [base + 74]
                    b_cap = _make_batch(
                        runner,
                        forward_mode=ForwardMode.DECODE,
                        req_slots=[req0_cap, req1_cap],
                    )
                    backend.init_forward_metadata_out_graph(b_cap, in_capture=True)
                    # Warmup once outside capture
                    _ = backend.forward_decode(q_cg, k_cg, v_cg, layer, b_cap)

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out_cg = backend.forward_decode(q_cg, k_cg, v_cg, layer, b_cap)

                    # Replay with longer sequences & fresh Q/K/V through fast_decode_plan
                    req0_rep = req0_cap + [base + 32]
                    req1_rep = req1_cap + [base + 75]
                    b_rep = _make_batch(
                        runner,
                        forward_mode=ForwardMode.DECODE,
                        req_slots=[req0_rep, req1_rep],
                    )
                    b_cap.out_cache_loc.copy_(b_rep.out_cache_loc)
                    q_cg.copy_(torch.randn_like(q_cg))
                    k_cg.copy_(torch.randn_like(k_cg) * 4.0)
                    v_cg.copy_(torch.randn_like(v_cg) * 2.0)
                    backend.init_forward_metadata_out_graph(b_rep, in_capture=False)
                    graph.replay()
                    torch.cuda.synchronize()

                    kr0, vr0 = _dequant_pool_slots(
                        runner.token_to_kv_pool,
                        0,
                        torch.tensor(req0_rep, device="cuda"),
                        k_scale,
                        v_scale,
                        dtype,
                    )
                    kr1, vr1 = _dequant_pool_slots(
                        runner.token_to_kv_pool,
                        0,
                        torch.tensor(req1_rep, device="cuda"),
                        k_scale,
                        v_scale,
                        dtype,
                    )
                    ref_cg = torch.cat(
                        [
                            _sdpa_reference(
                                q_cg[0:1], kr0, vr0, causal=False, sm_scale=sm_scale
                            ),
                            _sdpa_reference(
                                q_cg[1:2], kr1, vr1, causal=False, sm_scale=sm_scale
                            ),
                        ],
                        dim=0,
                    )
                    out_cg_view = out_cg.view(2, num_heads, head_dim)
                    rel_cg = (
                        (out_cg_view.float() - ref_cg.float()).norm()
                        / ref_cg.float().norm()
                    ).item()
                    self.assertLess(rel_cg, 2e-2)
                finally:
                    runner._server_args_override.restore()

    @torch.inference_mode()
    def test_hybrid_linear_kv_pool_sparse_layer_ids(self):
        """Mirror Qwen3.5 HybridLinearKVPool with sparse global layer IDs."""
        torch.manual_seed(99)
        num_heads, num_kv_heads, head_dim = 24, 4, 256
        dtype = torch.bfloat16
        sm_scale = head_dim**-0.5
        layer_ids = [3, 7]
        layer_scales = {3: (0.015, 0.008), 7: (0.005, 0.02)}

        runner = _NVFP4MockModelRunner(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=16,
            max_batch_size=1,
            max_context_len=64,
            dtype=dtype,
            disable_cuda_graph=True,
            hybrid_layer_ids=layer_ids,
            layer_scales=layer_scales,
        )
        try:
            backend = FlashInferAttnBackend(runner)
            self.assertTrue(backend.prefill_uses_native_fp4)
            self.assertTrue(backend.decode_uses_native_fp4)

            layers = [
                RadixAttention(
                    num_heads=num_heads,
                    head_dim=head_dim,
                    scaling=sm_scale,
                    num_kv_heads=num_kv_heads,
                    layer_id=lid,
                )
                for lid in layer_ids
            ]

            pref_slots = list(range(16, 40))
            b_ext = _make_batch(
                runner,
                forward_mode=ForwardMode.EXTEND,
                req_slots=[pref_slots],
                prefix_lens=[0],
                extend_lens=[len(pref_slots)],
            )
            backend.init_forward_metadata(b_ext)
            for layer in layers:
                q = torch.randn(
                    len(pref_slots), num_heads, head_dim, dtype=dtype, device="cuda"
                )
                k = (
                    torch.randn(
                        len(pref_slots),
                        num_kv_heads,
                        head_dim,
                        dtype=dtype,
                        device="cuda",
                    )
                    * 4.0
                )
                v = (
                    torch.randn(
                        len(pref_slots),
                        num_kv_heads,
                        head_dim,
                        dtype=dtype,
                        device="cuda",
                    )
                    * 2.0
                )
                backend.forward_extend(q, k, v, layer, b_ext)

            dec_slots = pref_slots + [40]
            b_dec = _make_batch(
                runner,
                forward_mode=ForwardMode.DECODE,
                req_slots=[dec_slots],
            )
            backend.init_forward_metadata(b_dec)
            for layer in layers:
                ks, vs = layer_scales[layer.layer_id]
                qd = torch.randn(1, num_heads, head_dim, dtype=dtype, device="cuda")
                kd = (
                    torch.randn(1, num_kv_heads, head_dim, dtype=dtype, device="cuda")
                    * 4.0
                )
                vd = (
                    torch.randn(1, num_kv_heads, head_dim, dtype=dtype, device="cuda")
                    * 2.0
                )
                out_d = backend.forward_decode(qd, kd, vd, layer, b_dec).view(
                    1, num_heads, head_dim
                )
                k_deq, v_deq = _dequant_pool_slots(
                    runner.token_to_kv_pool,
                    layer.layer_id,
                    torch.tensor(dec_slots, device="cuda"),
                    ks,
                    vs,
                    dtype,
                )
                ref_d = _sdpa_reference(
                    qd, k_deq, v_deq, causal=False, sm_scale=sm_scale
                )
                rel = (
                    (out_d.float() - ref_d.float()).norm() / ref_d.float().norm()
                ).item()
                self.assertLess(rel, 2e-2)
        finally:
            runner._server_args_override.restore()


if __name__ == "__main__":
    unittest.main()
