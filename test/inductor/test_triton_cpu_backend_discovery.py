# Owner(s): ["module: inductor"]
import os
import types
import unittest
from unittest import mock

import torch
from torch._dynamo.device_interface import CpuInterface
from torch._dynamo.exc import TritonUnavailableError
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)
from torch.utils._triton import (
    _get_triton_cpu_backend,
    has_triton,
    has_triton_cpu_backend,
    has_triton_package,
)


if has_triton_package():
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offset < N
        tl.store(
            Z + offset,
            tl.load(X + offset, mask, 0) + tl.load(Y + offset, mask, 0),
            mask,
        )


def make_backend(target_name="cpu"):
    class Compiler:
        @staticmethod
        def supports_target(target):
            return target.backend == target_name

    class Driver:
        pass

    return types.SimpleNamespace(compiler=Compiler, driver=Driver)


class TestTritonCPUBackendWithoutPackage(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_missing_triton_package(self):
        with mock.patch("torch.utils._triton.has_triton_package", return_value=False):
            self.assertIsNone(_get_triton_cpu_backend())


@unittest.skipUnless(has_triton_package(), "requires Triton")
class TestTritonCPUBackendDiscovery(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        has_triton.cache_clear()
        has_triton_cpu_backend.cache_clear()
        self.addCleanup(has_triton.cache_clear)
        self.addCleanup(has_triton_cpu_backend.cache_clear)

    def test_plugin_name_can_differ_from_target(self):
        backend = make_backend()
        registry = {"triton_shared": backend, "nvidia": make_backend("cuda")}
        runtime_driver = mock.Mock()
        default_backend = os.environ.get("TRITON_DEFAULT_BACKEND")
        with (
            mock.patch.dict(triton.backends.backends, registry, clear=True),
            mock.patch.object(triton.runtime, "driver", runtime_driver),
        ):
            self.assertIs(_get_triton_cpu_backend(), backend)
            self.assertTrue(has_triton_cpu_backend())
            CpuInterface.raise_if_triton_unavailable()
            self.assertEqual(triton.backends.backends, registry)
            self.assertEqual(runtime_driver.mock_calls, [])
            self.assertEqual(os.environ.get("TRITON_DEFAULT_BACKEND"), default_backend)

    def test_canonical_cpu_name_has_precedence(self):
        canonical = make_backend()
        with mock.patch.dict(
            triton.backends.backends,
            {"cpu": canonical, "triton_shared": make_backend()},
            clear=True,
        ):
            self.assertIs(_get_triton_cpu_backend(), canonical)

    def test_duplicate_aliases_are_one_provider(self):
        backend = make_backend()
        with mock.patch.dict(
            triton.backends.backends,
            {"first": backend, "second": backend},
            clear=True,
        ):
            self.assertIs(_get_triton_cpu_backend(), backend)

    def test_ambiguous_cpu_plugins_are_not_selected(self):
        with mock.patch.dict(
            triton.backends.backends,
            {"first": make_backend(), "second": make_backend()},
            clear=True,
        ):
            self.assertIsNone(_get_triton_cpu_backend())
            self.assertFalse(has_triton_cpu_backend())
            with self.assertRaisesRegex(TritonUnavailableError, "unambiguous CPU"):
                CpuInterface.raise_if_triton_unavailable()

    def test_gpu_only_registry_is_not_cpu_capable(self):
        with mock.patch.dict(
            triton.backends.backends, {"nvidia": make_backend("cuda")}, clear=True
        ):
            self.assertIsNone(_get_triton_cpu_backend())
            self.assertFalse(has_triton_cpu_backend())

    def test_inductor_selects_discovered_cpu_driver(self):
        from torch._inductor.runtime.triton_helpers import set_driver_to_cpu

        backend = make_backend()
        runtime_driver = types.SimpleNamespace(active=object(), set_active=mock.Mock())
        with (
            mock.patch.dict(
                triton.backends.backends, {"triton_shared": backend}, clear=True
            ),
            mock.patch.object(triton.runtime, "driver", runtime_driver),
        ):
            set_driver_to_cpu()
            runtime_driver.set_active.assert_called_once()
            self.assertIsInstance(
                runtime_driver.set_active.call_args.args[0], backend.driver
            )
            runtime_driver.active = backend.driver()
            runtime_driver.set_active.reset_mock()
            set_driver_to_cpu()
            runtime_driver.set_active.assert_not_called()


@unittest.skipUnless(has_triton_cpu_backend(), "requires a Triton CPU backend")
class TestTritonCPUKernelCapture(TestCase):
    hw_classification = HardwareClassification.CPU

    @parametrize("size", [1, 17, 1024])
    @torch._dynamo.config.patch(suppress_errors=False)
    def test_fullgraph_user_kernel(self, device, size):
        from torch._inductor import config

        def custom_add(x, y):
            output = torch.empty_like(x)
            add_kernel[(triton.cdiv(x.numel(), 256),)](x, y, output, x.numel(), 256)
            return output

        x = torch.arange(size, dtype=torch.float32, device=device) / 8
        y = torch.arange(size, dtype=torch.float32, device=device) / 16
        original_keys = tuple(triton.backends.backends)
        default_cpu_backend = config.cpu_backend
        with config.patch(compile_threads=1):
            compiled = torch.compile(
                custom_add, fullgraph=True, options={"cpu_backend": "triton"}
            )
            output = compiled(x, y)
        self.assertEqual(output, x + y)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(tuple(triton.backends.backends), original_keys)
        self.assertEqual(config.cpu_backend, default_cpu_backend)


instantiate_device_type_tests(TestTritonCPUKernelCapture, globals(), only_for="cpu")


if __name__ == "__main__":
    run_tests()
