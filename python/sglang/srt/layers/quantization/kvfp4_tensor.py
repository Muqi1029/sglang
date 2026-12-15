# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import torch

from sglang.srt.runtime_context import get_platform

E2M1_MAX = 6.0
_FP8_E4M3_MAX = 448.0
_HUMMING_SOURCE_DTYPE_STR = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def is_ada_or_hopper_nvfp4_platform(platform) -> bool:
    """Return True on Ada (SM89) or Hopper (SM90) for Humming + FlashInfer FA2
    NVFP4 KV cache.

    Explicitly excludes SM100/SM120 so Blackwell platform overrides take
    precedence even when unit tests run on an SM89 or SM90 host.
    """
    return not (
        getattr(platform, "is_sm100", False) or getattr(platform, "is_sm120", False)
    ) and (getattr(platform, "is_sm89", False) or getattr(platform, "is_sm90", False))


def _import_humming_ops():
    try:
        from humming import ops as humming_ops
    except ImportError as exc:
        raise ImportError(
            "NVFP4 KV cache on Ada (SM89) / Hopper (SM90) requires the "
            "`humming-kernels` package (`pip install humming-kernels`)."
        ) from exc
    return humming_ops


def _humming_nvfp4_quantize(
    tensor_2d: torch.Tensor, global_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D CUDA tensor [M, K] to packed NVFP4 + FP8 E4M3 block scales
    using Humming kernels (works on SM80+, targeted at Ada SM89 and Hopper SM90).
    """
    m, k = tensor_2d.shape
    if k % 16 != 0:
        raise ValueError(
            f"NVFP4 KV quantization requires head_dim divisible by 16, got {k}."
        )
    if m == 0 or k == 0:
        return (
            torch.empty((m, k // 2), dtype=torch.uint8, device=tensor_2d.device),
            torch.empty(
                (m, k // 16), dtype=torch.float8_e4m3fn, device=tensor_2d.device
            ),
        )

    source_dtype_str = _HUMMING_SOURCE_DTYPE_STR.get(tensor_2d.dtype)
    if source_dtype_str is None:
        raise ValueError(
            f"Unsupported input dtype for Humming NVFP4 KV quantization: {tensor_2d.dtype}. "
            "Expected bfloat16, float16, or float32."
        )

    humming_ops = _import_humming_ops()
    tensor_2d = tensor_2d.contiguous()
    fp4_i32, scales_f32, _ = humming_ops.quant_weight(
        tensor_2d,
        source_dtype_str=source_dtype_str,
        target_dtype_str="float4e2m1",
        group_size=16,
        has_scale=True,
        use_e8m0_scale=False,
        has_zero_point=False,
        is_fp_zero_point=False,
    )

    if k % 32 == 0:
        fp4_2d = humming_ops.pack_weight(fp4_i32, 4).view(torch.uint8)
    elif (m * k) % 32 == 0:
        fp4_2d = (
            humming_ops.pack_weight(fp4_i32.reshape(-1, 32), 4)
            .view(torch.uint8)
            .reshape(m, k // 2)
        )
    else:
        fp4_u8 = fp4_i32.to(torch.uint8)
        fp4_2d = ((fp4_u8[:, 1::2] << 4) | (fp4_u8[:, 0::2] & 0x0F)).contiguous()

    block_scales = (
        (scales_f32 / global_scale)
        .clamp(min=0.0, max=_FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return fp4_2d, block_scales


def _humming_nvfp4_dequantize(
    quant_2d: torch.Tensor,
    scales_2d: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed 2D CUDA NVFP4 [M, K/2] + FP8 E4M3 scales [M, K/16]
    using Humming kernels.
    """
    m, k_half = quant_2d.shape
    k = k_half * 2
    if m == 0 or k_half == 0:
        return torch.empty((m, k), dtype=dtype, device=quant_2d.device)

    humming_ops = _import_humming_ops()
    quant_2d = quant_2d.contiguous()
    if k_half % 16 == 0:
        fp4_i32 = humming_ops.unpack_weight(quant_2d.view(torch.int32), 4)
    elif (m * k_half) % 16 == 0:
        fp4_i32 = humming_ops.unpack_weight(
            quant_2d.reshape(-1, 16).view(torch.int32), 4
        ).reshape(m, k)
    else:
        fp4_i32 = torch.empty((m, k), dtype=torch.int32, device=quant_2d.device)
        fp4_i32[:, 0::2] = (quant_2d & 0x0F).to(torch.int32)
        fp4_i32[:, 1::2] = ((quant_2d >> 4) & 0x0F).to(torch.int32)

    float_vals = humming_ops.dequant_weight(fp4_i32, 2, 1, True)
    scaled = float_vals.view(m, k // 16, 16) * scales_2d.float().reshape(m, k // 16, 1)
    return (scaled.view(m, k) * global_scale).to(dtype)


# E2M1 format: 1 sign bit + 2 exponent bits + 1 mantissa bit = 4 bits
# 16 possible values: 0x0-0xF
# Negative values: 0x8-0xF (sign bit = 1)
# Positive values: 0x0-0x7 (sign bit = 0)
# Keep constants as Python literals. Compiled helpers materialize them with
# input.new_tensor(), so they follow the caller device without a global GPU tensor
# or a CPU tensor .to(device) in the hot path.
E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


class FP4MXBlock16KVQuantizeUtil:
    """Block-wise FP4 (E2M1) quantization for KV cache.

    Similar to MXFP4 but uses block_size=16 (MXFP4 spec defines block_size=32).
    Each block of 16 elements shares one uint8 exponent-only scale factor.
    """

    @staticmethod
    @torch.compile
    def batched_quantize(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """

        Quantize tensor to KVFP4 format
        Args:
            tensor: Input tensor of shape [B, M, N]

        Returns:
            quant_tensor: Quantized tensor of shape [B, M, N/2]
            scale_factors: Scale factors of shape [B, M*N/16]
        """
        b, m, n = tensor.shape

        # Reshape to [B, M*N/16, 16] for block-wise quantization
        reshaped = tensor.view(b, m * n // 16, 16)

        # Compute scale factors per block
        block_max = reshaped.abs().max(dim=-1, keepdim=True).values
        scale_exp = torch.ceil(torch.log2(torch.clamp(block_max / E2M1_MAX, min=1e-10)))
        scale_factors = (scale_exp + 127).squeeze(-1).to(torch.uint8)

        # Apply scaling
        scaled = reshaped / torch.exp2(scale_exp)

        # Quantize to FP4
        sign_bits = (scaled < 0).to(torch.uint8) << 3
        abs_vals = scaled.abs()

        # Pure tensor version (CUDA Graph safe)
        bounds = tensor.new_tensor(E2M1_BOUNDS, dtype=torch.float32)
        magnitude_bits = torch.sum(abs_vals.unsqueeze(-1) >= bounds, dim=-1)

        # Combine sign and magnitude
        fp4_vals = sign_bits + magnitude_bits.to(torch.uint8)

        # Pack two FP4 values into one uint8
        fp4_reshaped = fp4_vals.view(b, m, n)
        packed = (fp4_reshaped[..., 1::2] << 4) + fp4_reshaped[..., 0::2]

        return packed, scale_factors

    @staticmethod
    @torch.compile
    def batched_dequantize(
        quant_tensor: torch.Tensor,
        scale_factors: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """
        Dequantize KVFP4 tensor
        Args:
            quant_tensor: Quantized tensor of shape [B, M, N/2]
            scale_factors: Scale factors of shape [B, M*N/16]
            dtype: Target dtype for output

        Returns:
            Dequantized tensor of shape [B, M, N]
        """
        b, m, n_half = quant_tensor.shape
        n = n_half * 2

        # More efficient unpacking using bit operations
        fp4_vals = torch.empty(b, m, n, dtype=torch.uint8, device=quant_tensor.device)
        fp4_vals[..., 0::2] = quant_tensor & 0x0F
        fp4_vals[..., 1::2] = (quant_tensor >> 4) & 0x0F

        # Extract sign and magnitude
        sign_mask = (fp4_vals & 0x08) != 0
        magnitude_idx = fp4_vals & 0x07

        # Convert to float values
        values = quant_tensor.new_tensor(E2M1_VALUES[:8], dtype=torch.float32)
        float_vals = values[magnitude_idx.long()]
        float_vals = torch.where(sign_mask, -float_vals, float_vals)

        # Reshape for block-wise scaling
        reshaped = float_vals.view(b, m * n // 16, 16)

        # Apply scale factors
        scale_exp = scale_factors.float() - 127
        scaled = reshaped * torch.exp2(scale_exp.unsqueeze(-1))

        return scaled.view(b, m, n).to(dtype)


class NVFP4KVQuantizeUtil:
    """Utility class for NVFP4 quantization and dequantization with two-level scaling
    (global FP32 + block FP8 E4M3).

    Quantize formula:  x_fp4 * block_scale * global_scale = x_bf16
    - Quantize: ``nvfp4_kv_quantize`` (SM100/SM120), Humming ``quant_weight`` +
      ``pack_weight`` (Ada SM89 / Hopper SM90)
    - Dequantize: ``nvfp4_kv_dequantize`` (SM100/SM120), Humming ``unpack_weight``
      + ``dequant_weight`` on CUDA (Ada SM89 / Hopper SM90), or pure PyTorch
      E2M1 LUT on CPU
    """

    @staticmethod
    def quantize(
        tensor: torch.Tensor, global_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize BF16/FP16 tensor to NVFP4 format.

        Uses ``nvfp4_kv_quantize`` on SM100/SM120 (native PTX), and Humming
        CUDA kernels on Ada (SM89) / Hopper (SM90).

        Args:
            tensor: Input tensor of shape [B, M, N]
            global_scale: Global scale factor (float32 scalar or 1-element tensor)

        Returns:
            (fp4_data, block_scales, global_scale):
                fp4_data: shape [B, M, N/2], dtype uint8
                block_scales: shape [B, M, N/16], dtype float8_e4m3fn
                global_scale: passthrough
        """
        platform = get_platform()
        is_blackwell_nvfp4 = platform.is_sm100 or platform.is_sm120
        is_ada_hopper = is_ada_or_hopper_nvfp4_platform(platform)
        assert is_blackwell_nvfp4 or is_ada_hopper, (
            "NVFP4 KV cache quantize requires SM89/SM90 (Humming) or SM100/SM120 GPU"
        )

        b, m, n = tensor.shape
        tensor_2d = tensor.reshape(b * m, n)

        # The KV cache path passes preloaded per-layer scales already on device.
        # Keep scalar/0-d support for tests and future fallback paths, but do not
        # silently move tensor scales here.
        if isinstance(global_scale, (int, float)):
            global_scale = torch.tensor(
                [global_scale], dtype=torch.float32, device=tensor.device
            )
        elif global_scale.dim() == 0:
            global_scale = global_scale.unsqueeze(0)
        elif global_scale.device != tensor.device:
            raise ValueError(
                "NVFP4 global scale tensor must already be on the KV tensor device."
            )

        if is_blackwell_nvfp4:
            from flashinfer import nvfp4_kv_quantize

            # nvfp4_kv_quantize takes global_scale directly (not inverted)
            fp4_2d, scales_2d = nvfp4_kv_quantize(tensor_2d, global_scale)
        else:
            fp4_2d, scales_2d = _humming_nvfp4_quantize(tensor_2d, global_scale)

        fp4_data = fp4_2d.view(b, m, fp4_2d.shape[-1])
        block_scales = scales_2d.view(b, m, scales_2d.shape[-1]).view(
            torch.float8_e4m3fn
        )
        return fp4_data, block_scales, global_scale

    @staticmethod
    def dequantize(
        quant_tensor: torch.Tensor,
        block_scales: torch.Tensor,
        global_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Dequantize NVFP4 tensor to BF16/FP16.

        Uses ``nvfp4_kv_dequantize`` on SM100/SM120, Humming CUDA kernels on
        Ada (SM89) / Hopper (SM90) CUDA tensors, and pure PyTorch E2M1 LUT on
        CPU tensors.

        Args:
            quant_tensor: Packed FP4 data of shape [B, M, N/2] (uint8)
            block_scales: Per-block FP8 E4M3 scales of shape [B, M, N/16]
            global_scale: Global scale factor (float32)
            dtype: Output dtype (bfloat16 or float16)

        Returns:
            Dequantized tensor of shape [B, M, N]
        """

        b, m, n_half = quant_tensor.shape

        # The KV cache path passes preloaded per-layer scales already on device.
        # Keep scalar/0-d support for tests and future fallback paths, but do not
        # silently move tensor scales here.
        if isinstance(global_scale, (int, float)):
            global_scale = torch.tensor(
                [global_scale], dtype=torch.float32, device=quant_tensor.device
            )
        elif global_scale.dim() == 0:
            global_scale = global_scale.unsqueeze(0)
        elif global_scale.device != quant_tensor.device:
            raise ValueError(
                "NVFP4 global scale tensor must already be on the KV tensor device."
            )

        platform = get_platform()
        if platform.is_sm100 or platform.is_sm120:
            from flashinfer import nvfp4_kv_dequantize

            quant_2d = quant_tensor.view(torch.uint8).reshape(b * m, n_half)
            scales_2d = block_scales.view(torch.uint8).reshape(b * m, -1)
            output_2d = nvfp4_kv_dequantize(
                quant_2d, scales_2d, global_scale, output_dtype=dtype
            )
            return output_2d.reshape(b, m, -1)
        else:
            assert is_ada_or_hopper_nvfp4_platform(platform), (
                "NVFP4 KV cache dequantize requires SM89/SM90 or SM100/SM120 GPU"
            )
            if quant_tensor.is_cuda:
                quant_2d = quant_tensor.view(torch.uint8).reshape(b * m, n_half)
                scales_2d = block_scales.view(torch.float8_e4m3fn).reshape(
                    b * m, block_scales.shape[-1]
                )
                output_2d = _humming_nvfp4_dequantize(
                    quant_2d, scales_2d, global_scale, dtype
                )
                return output_2d.reshape(b, m, n_half * 2)
            # Pure PyTorch fallback for CPU tensors
            n = n_half * 2
            fp4_vals = torch.empty(
                b, m, n, dtype=torch.uint8, device=quant_tensor.device
            )
            fp4_vals[..., 0::2] = quant_tensor & 0x0F
            fp4_vals[..., 1::2] = (quant_tensor >> 4) & 0x0F
            values = quant_tensor.new_tensor(E2M1_VALUES, dtype=torch.float32)
            float_vals = values[fp4_vals.long()]
            reshaped = float_vals.view(b, m * n // 16, 16)
            block_scales_float = block_scales.float().reshape(b, m * n // 16, 1)
            scaled = reshaped * block_scales_float
            return (scaled.view(b, m, n) * global_scale).to(dtype)
