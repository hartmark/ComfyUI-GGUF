import importlib.util
import sys
import unittest
from pathlib import Path

import torch


def load_portable_int8():
    path = Path(__file__).parents[1] / "portable_int8.py"
    spec = importlib.util.spec_from_file_location("comfyui_gguf_portable_int8", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


portable_int8 = load_portable_int8()


def reference_unpack(packed, k):
    x = packed.to(torch.int32)
    lo = x & 0xF
    hi = (x >> 4) & 0xF
    w = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], k)
    return torch.where(w >= 8, w - 16, w)


def reference_linear(x, packed, scale, bias, group, qmax):
    """Float64 reference of the same quantized computation."""
    n, k_half = packed.shape
    k = k_half * 2
    h = portable_int8.regular_hadamard(group, "cpu", torch.float64)
    x2d = x.reshape(-1, k).double()
    x_rot = (x2d.reshape(-1, k // group, group) @ h).reshape(-1, k)
    amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    q = (x_rot * (qmax / amax)).round().clamp(-qmax, qmax)
    w = reference_unpack(packed, k).double()
    out = (q @ w.t()) * (amax / qmax) * scale.double().reshape(1, -1)
    if bias is not None:
        out = out + bias.double()
    return out.reshape(*x.shape[:-1], n)


def dense_reference(x, packed, scale, bias, group):
    """The previous dense path: dequantize, un-rotate, float matmul."""
    n, k_half = packed.shape
    k = k_half * 2
    h = portable_int8.regular_hadamard(group, "cpu", torch.float64)
    w_rot = reference_unpack(packed, k).double() * scale.double().reshape(-1, 1)
    w = (w_rot.reshape(n, k // group, group) @ h).reshape(n, k)
    out = x.double() @ w.t()
    if bias is not None:
        out = out + bias.double()
    return out


class PortableInt8Tests(unittest.TestCase):
    def test_unpack_matches_nibble_reference_for_every_byte(self):
        packed = torch.arange(-128, 128, dtype=torch.int8).reshape(2, 128)
        got = portable_int8.unpack_int4_to_int8(packed, 256)
        self.assertEqual(got.dtype, torch.int8)
        self.assertTrue(torch.equal(got.to(torch.int32), reference_unpack(packed, 256)))

    def test_matches_quantized_reference(self):
        torch.manual_seed(0)
        for linear_dtype, qmax in (("int8", 127.0), ("int4", 7.0)):
            for bias in (None, torch.randn(96)):
                x = torch.randn(2, 5, 512)
                packed = torch.randint(-128, 128, (96, 256), dtype=torch.int8)
                scale = torch.rand(96) * 0.01 + 1e-3
                got = portable_int8.convrot_int4_linear(x, packed, scale, bias, 256, linear_dtype)
                want = reference_linear(x, packed, scale, bias, 256, qmax)
                self.assertEqual(got.shape, (2, 5, 96))
                self.assertEqual(got.dtype, x.dtype)
                torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)

    def test_w4a8_is_close_to_dense_dequantized_linear(self):
        torch.manual_seed(1)
        x = torch.randn(64, 1024)
        packed = torch.randint(-128, 128, (128, 512), dtype=torch.int8)
        scale = torch.rand(128) * 0.01 + 1e-3
        got = portable_int8.convrot_int4_linear(x, packed, scale, None, 256, "int8").double()
        want = dense_reference(x, packed, scale, None, 256)
        rel = ((got - want).norm() / want.norm()).item()
        self.assertLess(rel, 2e-2)

    def test_int8_linear_matches_quantized_reference(self):
        torch.manual_seed(2)
        for convrot in (False, True):
            for scale in (torch.tensor([0.004]), torch.rand(80) * 0.01 + 1e-3):
                x = torch.randn(3, 7, 512)
                w = torch.randint(-127, 128, (80, 512), dtype=torch.int8)
                bias = torch.randn(80)
                got = portable_int8.int8_linear(x, w, scale, bias, convrot, 256)
                x2d = x.reshape(-1, 512).double()
                if convrot:
                    h = portable_int8.regular_hadamard(256, "cpu", torch.float64)
                    x2d = (x2d.reshape(-1, 2, 256) @ h).reshape(-1, 512)
                amax = x2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
                q = (x2d * (127.0 / amax)).round().clamp(-127, 127)
                want = (q @ w.double().t()) * (amax / 127.0) * scale.double().reshape(1, -1) + bias.double()
                torch.testing.assert_close(got.double(), want.reshape(3, 7, 80), rtol=1e-4, atol=1e-4)

    def test_rejects_mismatched_shapes(self):
        packed = torch.zeros((8, 128), dtype=torch.int8)
        with self.assertRaises(ValueError):
            portable_int8.convrot_int4_linear(torch.zeros(1, 512), packed, torch.ones(8), None, 256, "int8")
        with self.assertRaises(ValueError):
            portable_int8.convrot_int4_linear(torch.zeros(1, 256), packed, torch.ones(8), None, 256, "fp8")

    def test_cpu_and_cuda_never_take_the_portable_path(self):
        self.assertFalse(portable_int8.int_mm_supported("cpu"))
        self.assertFalse(portable_int8.int_mm_supported(torch.device("cuda", 0)))


if __name__ == "__main__":
    unittest.main()


def _vulkan():
    try:
        import torchvulkan  # noqa: F401
        torch.empty(1, device="vulkan")
        return hasattr(torch.ops.torchvulkan, "rotate_quantize_per_row")
    except Exception:
        return False


@unittest.skipUnless(_vulkan(), "needs torchvulkan with its fused DiT ops")
class TorchVulkanFusedPathTests(unittest.TestCase):
    """On a Vulkan device the int4 unpack and the rotation + quantization run as torchvulkan's fused ops."""

    def test_unpack_matches_reference(self):
        g = torch.Generator().manual_seed(0)
        packed = torch.randint(-128, 128, (64, 96), generator=g, dtype=torch.int8)
        got = portable_int8.unpack_int4_to_int8(packed.to("vulkan"), 192)
        self.assertTrue(torch.equal(got.cpu().to(torch.int32), reference_unpack(packed, 192)))

    def test_w4a8_linear_matches_float64_reference(self):
        g = torch.Generator().manual_seed(1)
        n, k, group = 96, 512, 256
        x = torch.randn(3, 7, k, generator=g).to(torch.bfloat16)
        packed = torch.randint(-128, 128, (n, k // 2), generator=g, dtype=torch.int8)
        scale = torch.rand(n, generator=g) * 0.01 + 0.001
        bias = torch.randn(n, generator=g).to(torch.bfloat16)
        calls = []
        orig = portable_int8._torchvulkan_op

        def recording(device, name):
            calls.append(name)
            return orig(device, name)

        portable_int8._torchvulkan_op = recording
        try:
            got = portable_int8.convrot_int4_linear(x.to("vulkan"), packed.to("vulkan"), scale.to("vulkan"), bias.to("vulkan"), group, "int8")
        finally:
            portable_int8._torchvulkan_op = orig
        self.assertIn("rotate_quantize_per_row", calls)
        self.assertIn("unpack_int4", calls)
        want = reference_linear(x.float(), packed, scale, bias.float(), group, 127.0)
        # one activation code may round the other way at a .5 boundary; bfloat16 output
        torch.testing.assert_close(got.cpu().double(), want.reshape(got.shape), rtol=2e-2, atol=2e-2 * want.abs().max().item())
