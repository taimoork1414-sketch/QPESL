import math

import torch


def quantize_dequantize(tensor: torch.Tensor, bits: int = 8) -> torch.Tensor:
    if not tensor.is_floating_point():
        raise TypeError("Only floating-point tensors can be quantized.")
    if bits < 2 or bits > 8:
        raise ValueError("bits must be between 2 and 8.")
    if not torch.isfinite(tensor).all():
        raise ValueError("The tensor must contain only finite values.")

    max_value = tensor.detach().abs().amax()
    max_quantized = (1 << (bits - 1)) - 1
    scale = torch.where(max_value > 0, max_value / max_quantized, torch.ones_like(max_value))
    quantized = torch.round(tensor / scale).clamp(-max_quantized, max_quantized)
    return quantized.to(torch.int8).to(tensor.dtype) * scale


def estimate_payload_bytes(tensor: torch.Tensor, bits: int = 8) -> int:
    if bits < 2 or bits > 8:
        raise ValueError("bits must be between 2 and 8.")

    quantized_bytes = math.ceil(bits / 8) * tensor.numel()
    scale_bytes = torch.tensor([], dtype=torch.float32).element_size()
    return quantized_bytes + scale_bytes
