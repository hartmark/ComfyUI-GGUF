# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""Integer GEMM path for packed ConvRot INT4 weights on devices without a comfy_kitchen kernel.

comfy_kitchen runs Q4_CR / Q4_CR_L layers as integer GEMMs on CUDA and HIP only.
On other accelerators (for example torchvulkan's ``vulkan`` device) the layer
used to dequantize the full weight to the compute dtype on every forward,
un-rotate it and run a float matmul. Where the device implements
``torch._int_mm``, this module runs the same layer as an INT8 GEMM instead:

1. rotate the activation with the block-diagonal Hadamard (the weight is stored
   pre-rotated, so ``rot(x) @ rot(W).T == x @ W.T``),
2. quantize each activation row symmetrically to INT8 (Q4_CR_L / W4A8) or to
   INT4 codes held in INT8 (Q4_CR_W4A4, matching comfy_kitchen's eager
   W4A4 semantics),
3. sign-extend the packed INT4 weight codes to INT8 with two shifts,
4. ``torch._int_mm`` with exact INT32 accumulation,
5. scale by the per-row activation scale and per-output-channel weight scale.

The weight stays packed in memory; it is unpacked per call (one elementwise
pass over K/2 bytes per output channel).

Mixed Q8_CR layers of a Q4_CR file use the same per-row INT8 GEMM on their stored
INT8 weight (``int8_linear``).
"""
import math

import torch

_INT_MM_SUPPORT = {}
_HADAMARD_CACHE = {}

# Device types that never take this path: CUDA/ROCm use comfy_kitchen's
# kernels, CPU keeps the existing dense fallback.
_EXCLUDED_DEVICE_TYPES = frozenset({"cpu", "cuda", "meta"})


def int_mm_supported(device):
    """Whether ``torch._int_mm`` runs on ``device``'s type. Probed once per device type."""
    device = torch.device(device)
    if device.type in _EXCLUDED_DEVICE_TYPES:
        return False
    supported = _INT_MM_SUPPORT.get(device.type)
    if supported is None:
        try:
            a = torch.ones((32, 32), dtype=torch.int8, device=device)
            out = torch._int_mm(a, a)
            supported = out.device.type == device.type and int(out[0, 0].item()) == 32
        except Exception:
            supported = False
        _INT_MM_SUPPORT[device.type] = supported
    return supported


def regular_hadamard(size, device, dtype):
    """Normalized regular (Sylvester) Hadamard of a power-of-4 size, cached per device and dtype."""
    key = (size, str(device), dtype)
    h = _HADAMARD_CACHE.get(key)
    if h is None:
        if size < 4 or (size & (size - 1)) != 0 or not math.log(size, 4).is_integer():
            raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
        h4 = torch.tensor(
            [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
            dtype=torch.float32,
        )
        h = h4
        while h.shape[0] < size:
            h = torch.kron(h, h4)
        h = (h / (size ** 0.5)).to(device=device, dtype=dtype)
        _HADAMARD_CACHE[key] = h
    return h


def unpack_int4_to_int8(packed, k):
    """Sign-extend packed two's-complement INT4 codes ``[N, K/2]`` to INT8 ``[N, K]``.

    Byte ``j`` holds element ``2j`` in its low nibble and ``2j + 1`` in its high nibble.
    """
    fused = _torchvulkan_op(packed.device, "unpack_int4")
    if fused is not None and packed.dim() == 2:
        # torchvulkan unpacks in one pass instead of two shifts, a stack and a reshape
        return fused(packed)
    packed = packed.to(torch.int8)
    lo = torch.bitwise_left_shift(packed, 4) >> 4
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], k)


def quantize_rows_symmetric(x, qmax):
    """Per-row symmetric quantization to ``[-qmax, qmax]`` codes in INT8 plus float32 row scales."""
    fused = _fused_quantize_per_row(x)
    if fused is not None:
        # torchvulkan computes the same float32 expression in one pass per row
        return fused(x, float(qmax))
    amax = x.abs().amax(dim=-1, keepdim=True).float().clamp_(min=1e-10)
    q = (x.float() * (qmax / amax)).round_().clamp_(-qmax, qmax).to(torch.int8)
    return q, amax.div_(qmax)


def _int8_linear(x, w, weight_scale, bias, convrot_groupsize, qmax):
    """Shared body: optional rotation, per-row quantization, INT8 GEMM, scaling."""
    n, k = w.shape
    out_dtype = x.dtype
    lead_shape = x.shape[:-1]
    x2d = x.reshape(-1, k)
    m = x2d.shape[0]
    rotate_quantize = _torchvulkan_op(x2d.device, "rotate_quantize_per_row") if convrot_groupsize else None
    if rotate_quantize is not None and x2d.dtype in (torch.float32, torch.float16, torch.bfloat16):
        # torchvulkan rotates and quantizes each row in one pass, the rotated row never leaving shared memory
        q, x_scale = rotate_quantize(x2d, convrot_groupsize, float(qmax))
    else:
        if convrot_groupsize:
            h = regular_hadamard(convrot_groupsize, x2d.device, x2d.dtype)
            x2d = torch.matmul(x2d.reshape(m, k // convrot_groupsize, convrot_groupsize), h).reshape(m, k)
        q, x_scale = quantize_rows_symmetric(x2d, qmax)
    w_scale = weight_scale.to(device=q.device, dtype=torch.float32).reshape(1, -1)
    if w_scale.numel() == 1:
        w_scale = w_scale.expand(1, n)
    fused = _fused_int_mm_scaled(q.device)
    if fused is not None and out_dtype in (torch.float32, torch.float16, torch.bfloat16):
        # torchvulkan scales and adds the bias in the GEMM's epilogue; the INT32 result never reaches memory
        out = fused(q, w.t(), x_scale, w_scale, bias, out_dtype)
    else:
        acc = torch._int_mm(q, w.t())
        out = acc.float().mul_(x_scale).mul_(w_scale).to(out_dtype)
        if bias is not None:
            out = out + bias.to(device=out.device, dtype=out_dtype)
    return out.reshape(*lead_shape, n)


def _torchvulkan_op(device, name):
    """A torchvulkan op for a tensor on its device, if this torchvulkan has it."""
    if device.type != "vulkan":
        return None
    try:
        return getattr(torch.ops.torchvulkan, name)
    except (AttributeError, RuntimeError):
        return None


def _fused_int_mm_scaled(device):
    """torchvulkan's fused ``int_mm_scaled`` for its own device, if this torchvulkan has it."""
    if device.type != "vulkan":
        return None
    try:
        return torch.ops.torchvulkan.int_mm_scaled
    except (AttributeError, RuntimeError):
        return None


def convrot_int4_linear(x, packed, weight_scale, bias, convrot_groupsize, linear_dtype):
    """``x @ W.T + bias`` for a packed ConvRot INT4 weight via ``torch._int_mm``.

    ``linear_dtype`` "int8" quantizes activations to INT8 (Q4_CR_L / W4A8); "int4"
    quantizes them to INT4 codes (Q4_CR_W4A4).
    """
    if linear_dtype not in {"int4", "int8"}:
        raise ValueError(f"ConvRot linear_dtype must be 'int4' or 'int8', got {linear_dtype!r}")
    k = packed.shape[1] * 2
    if x.shape[-1] != k:
        raise ValueError(f"Input K={x.shape[-1]} does not match packed weight K={k}")
    if k % convrot_groupsize != 0:
        raise ValueError(f"Input K={k} not divisible by convrot_groupsize {convrot_groupsize}")
    w = unpack_int4_to_int8(packed, k)
    return _int8_linear(x, w, weight_scale, bias, convrot_groupsize, 127.0 if linear_dtype == "int8" else 7.0)


def int8_linear(x, weight, weight_scale, bias, convrot=False, convrot_groupsize=256):
    """``x @ W.T + bias`` for an INT8 weight ``[N, K]`` (Q8_CR) with a scalar or per-channel scale.

    With ``convrot`` the weight is stored pre-rotated and the activation is rotated here.
    """
    k = weight.shape[1]
    if x.shape[-1] != k:
        raise ValueError(f"Input K={x.shape[-1]} does not match weight K={k}")
    if convrot and k % convrot_groupsize != 0:
        raise ValueError(f"Input K={k} not divisible by convrot_groupsize {convrot_groupsize}")
    if weight_scale.numel() not in (1, weight.shape[0]):
        raise ValueError(f"INT8 weight scale must be scalar or per-channel, got {tuple(weight_scale.shape)}")
    return _int8_linear(x, weight.to(torch.int8), weight_scale, bias, convrot_groupsize if convrot else 0, 127.0)


def _fused_quantize_per_row(x):
    """torchvulkan's one-pass ``quantize_per_row`` for a 2D tensor on its device, if this torchvulkan has it."""
    if x.device.type != "vulkan" or x.dim() != 2 or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    try:
        return torch.ops.torchvulkan.quantize_per_row
    except (AttributeError, RuntimeError):
        return None
