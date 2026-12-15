"""Unit tests for KV cache quantization strategies - no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=22, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase


class TestCPUFP8KVCacheMethod(CustomTestCase):
    def test_static_scale_quantize_and_store(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(4, 2, 8, 1, "cpu")
        loc = torch.tensor([1, 3])
        cache_k = torch.randn(2, 2, 8, dtype=torch.bfloat16)
        cache_v = torch.randn(2, 2, 8, dtype=torch.bfloat16)

        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            loc,
            cache_k,
            cache_v,
            k_scale=0.5,
            v_scale=0.25,
            native_k_scale_buffer=None,
            native_v_scale_buffer=None,
        )

        torch.testing.assert_close(
            buffers["k_buffer"][0][loc].float(),
            (cache_k / 0.5).to(torch.float8_e4m3fn).float(),
        )
        torch.testing.assert_close(
            buffers["v_buffer"][0][loc].float(),
            (cache_v / 0.25).to(torch.float8_e4m3fn).float(),
        )
        self.assertIsNone(buffers["k_scale_buffer"])
        self.assertIsNone(buffers["v_scale_buffer"])
        self.assertEqual(method.compute_cell_size(2, 8, 1, 4), 128)

    def test_defaults_to_unit_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(1, 1, 8, 1, "cpu")
        cache = torch.ones(1, 1, 8, dtype=torch.bfloat16)
        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            torch.tensor([0]),
            cache,
            cache,
        )

        expected = cache.to(torch.float8_e4m3fn)
        torch.testing.assert_close(buffers["k_buffer"][0][0], expected[0])
        torch.testing.assert_close(buffers["v_buffer"][0][0], expected[0])


class TestNVFP4KVCacheMethod(CustomTestCase):
    """Test NVFP4KVCacheMethod buffer creation and properties."""

    def test_native_v_scale_swizzle_reference(self):
        from sglang.test.kernels.nvfp4_kv_reference import (
            nvfp4_v_scale_swizzle_indices,
        )

        token = torch.arange(16)[:, None]
        scale = torch.arange(8)[None, :]
        swizzled_token, swizzled_scale = nvfp4_v_scale_swizzle_indices(
            token, scale, scale_dim=8
        )

        # Every logical (token, scale) pair maps bijectively inside each
        # four-token group and agrees with FlashInfer/TRT-LLM's published map.
        flat = (swizzled_token * 8 + swizzled_scale).flatten()
        self.assertEqual(torch.unique(flat).numel(), 16 * 8)
        self.assertEqual(
            (swizzled_token[3, 7].item(), swizzled_scale[3, 7].item()), (3, 7)
        )
        self.assertEqual(
            (swizzled_token[1, 4].item(), swizzled_scale[1, 4].item()), (2, 1)
        )

    def test_sm100_scale_loading_preserves_uncalibrated_fallback(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(1.0),
            v_scale=torch.tensor(1.0),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        self.assertEqual(method.get_bmm_scales(0), (1.0, 1.0))

    def test_sm100_scale_loading_converts_calibrated_checkpoint_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(0.002),
            v_scale=torch.tensor(0.003),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        k_scale, v_scale = method.get_bmm_scales(0)
        self.assertAlmostEqual(k_scale, 0.012)
        self.assertAlmostEqual(v_scale, 0.018)

    def test_ada_and_hopper_attention_accesses_use_flashinfer_native_fp4(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            KVCacheAttentionAccessKind,
            NVFP4KVCacheMethod,
        )

        platforms = [
            (
                "sm89",
                SimpleNamespace(
                    is_sm89=True, is_sm90=False, is_sm100=False, is_sm120=False
                ),
            ),
            (
                "sm90",
                SimpleNamespace(
                    is_sm89=False, is_sm90=True, is_sm100=False, is_sm120=False
                ),
            ),
        ]
        for label, plat in platforms:
            with self.subTest(platform=label):
                with patch(
                    "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
                    return_value=plat,
                ):
                    method = NVFP4KVCacheMethod(num_layers=2, device="cpu", page_size=1)
                    prefill_access = method.resolve_attention_access(
                        "prefill", "flashinfer"
                    )
                    decode_access = method.resolve_attention_access(
                        "decode", "flashinfer"
                    )
                    self.assertIsNotNone(prefill_access)
                    self.assertIsNotNone(decode_access)
                    self.assertEqual(
                        prefill_access.kind, KVCacheAttentionAccessKind.NATIVE_FP4
                    )
                    self.assertEqual(
                        decode_access.kind, KVCacheAttentionAccessKind.NATIVE_FP4
                    )
                    self.assertEqual(prefill_access.attention_kv_dtype, torch.uint8)
                    self.assertEqual(decode_access.attention_kv_dtype, torch.uint8)
                    self.assertIsNone(prefill_access.workspace_dtype)
                    self.assertIsNone(
                        method.resolve_attention_access("prefill", "trtllm_mha")
                    )
                    self.assertIsNone(
                        method.resolve_attention_access("decode", "trtllm_mha")
                    )

                    method.configure_attention_backends("flashinfer", "flashinfer")
                    self.assertFalse(method.needs_dequant_workspace())
                    self.assertIsNone(method.dequant_workspace_dtype())
                    self.assertTrue(method.has_native_fp4_access())
                    self.assertFalse(method.needs_native_fp4_scales())
                    self.assertTrue(method.needs_linear_scale_buffer())

                    buffers = method.create_buffers(
                        size=16, head_num=4, head_dim=256, layer_num=2, device="cpu"
                    )
                    self.assertEqual(buffers["k_buffer"][0].shape, (16, 4, 128))
                    self.assertEqual(buffers["k_buffer"][0].dtype, torch.uint8)
                    self.assertEqual(buffers["k_scale_buffer"][0].shape, (16, 4, 16))
                    self.assertEqual(buffers["k_scale_buffer"][0].dtype, torch.uint8)
                    self.assertIsNone(buffers["native_k_scale_buffer"])
                    self.assertIsNone(buffers["native_v_scale_buffer"])
                    self.assertIsNone(buffers["dq_k_buffer"])
                    self.assertIsNone(buffers["dq_v_buffer"])

                    # 16 layers, 4 KV heads, head_dim=256, kv_size=1:
                    # fp4 = 4 * 128 * 16 * 2 = 16384; scales = 4 * 16 * 16 * 2 = 2048; dq = 0
                    self.assertEqual(method.compute_cell_size(4, 256, 16, 1), 18432)

    def test_ada_and_hopper_scale_loading_preserves_calibrated_scales_for_hybrid_ids(
        self,
    ):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        # Mirror Qwen3.5 hybrid layers where full attention lives on layer.attn
        # with sparse global layer IDs (e.g. 3 and 7) and calibrated amax/(6*448) scales.
        attn_3 = SimpleNamespace(
            layer_id=3, k_scale=torch.tensor(0.002), v_scale=torch.tensor(0.003)
        )
        attn_7 = SimpleNamespace(
            layer_id=7, k_scale=torch.tensor(0.004), v_scale=torch.tensor(1.0)
        )
        model = SimpleNamespace(
            layers=[
                SimpleNamespace(linear_attn=object()),
                SimpleNamespace(attn=attn_3),
                SimpleNamespace(attn=attn_7),
            ]
        )
        for label, plat in (
            (
                "sm89",
                SimpleNamespace(
                    is_sm89=True, is_sm90=False, is_sm100=False, is_sm120=False
                ),
            ),
            (
                "sm90",
                SimpleNamespace(
                    is_sm89=False, is_sm90=True, is_sm100=False, is_sm120=False
                ),
            ),
        ):
            with self.subTest(platform=label):
                with patch(
                    "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
                    return_value=plat,
                ):
                    method = NVFP4KVCacheMethod(num_layers=2, device="cpu")
                    method.load_scales_from_model(model)
                    k3, v3 = method.get_bmm_scales(3)
                    k7, v7 = method.get_bmm_scales(7)
                    self.assertAlmostEqual(k3, 0.002)
                    self.assertAlmostEqual(v3, 0.003)
                    self.assertAlmostEqual(k7, 0.004)
                    self.assertAlmostEqual(v7, 1.0)


class TestFP4MXBlock16KVQuantizeUtil(CustomTestCase):
    """Test the existing block-16 FP4 FP4MXBlock16KVQuantizeUtil roundtrip."""

    def test_roundtrip_cpu(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        x = torch.randn(4, 8, 128, dtype=torch.bfloat16)
        packed, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
        reconstructed = FP4MXBlock16KVQuantizeUtil.batched_dequantize(packed, scales)

        self.assertEqual(reconstructed.shape, x.shape)
        rel_error = (
            x.float() - reconstructed.float()
        ).abs().mean() / x.float().abs().mean()
        self.assertLess(rel_error, 0.5)


class TestNVFP4KVQuantizeUtilSM90Dequantize(CustomTestCase):
    """The SM90 dequantize fallback is pure PyTorch, so it runs on CPU."""

    _SM90 = SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)
    _SM89 = SimpleNamespace(is_sm89=True, is_sm90=False, is_sm100=False, is_sm120=False)

    def test_dequantize_matches_reference_for_every_shape(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            E2M1_VALUES,
            NVFP4KVQuantizeUtil,
        )
        from sglang.test.quant_ref_utils import nvfp4_kv_quantize

        global_scale = torch.tensor([0.5])
        # [tokens, heads, head_dim], as the KV cache stores it
        for plat in (self._SM90, self._SM89):
            for b, m, n in [(1, 1, 32), (1, 4, 32), (3, 1, 64), (5, 8, 128)]:
                x = torch.randn(b * m, n, dtype=torch.bfloat16)
                packed, scales = nvfp4_kv_quantize(x, global_scale)

                codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).view(b * m, n)
                block_scales = scales.view(torch.float8_e4m3fn).float()
                expected = (
                    torch.tensor(E2M1_VALUES)[codes.long()].view(b * m, n // 16, 16)
                    * block_scales.unsqueeze(-1)
                    * global_scale
                ).view(b, m, n)

                with patch(
                    "sglang.srt.layers.quantization.kvfp4_tensor.get_platform",
                    return_value=plat,
                ):
                    out = NVFP4KVQuantizeUtil.dequantize(
                        packed.view(b, m, n // 2),
                        scales.view(torch.float8_e4m3fn).view(b, m, n // 16),
                        global_scale,
                        dtype=torch.float32,
                    )

                self.assertEqual(out.shape, (b, m, n))
                torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
