# Owner(s): ["module: inductor"]

import importlib
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)
from torch.utils import _triton as triton_utils


class TestTritonUtils(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_triton_riscv_option_name(self):
        from torch._inductor import list_options

        options = list_options()
        self.assertIn("triton_riscv", options)
        self.assertNotIn("triton_backend", options)
        with self.assertRaisesRegex(ValueError, "Unknown triton_riscv="):
            triton_utils.validate_triton_provider("unknown")

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_select_riscv_cpu_provider(self):
        import triton.backends

        with (
            mock.patch.object(
                triton.backends, "backends", {"cpu": object(), "riscv": object()}
            ),
            mock.patch.object(triton_utils.platform, "machine", return_value="riscv64"),
        ):
            self.assertEqual(triton_utils.get_triton_cpu_backend(), "cpu")
            self.assertEqual(
                triton_utils.get_triton_cpu_backend(require_riscv=True), "riscv"
            )
            with mock.patch.dict(
                triton.backends.backends, {"riscv": object()}, clear=True
            ):
                self.assertEqual(triton_utils.get_triton_cpu_backend(), "riscv")
            with mock.patch.dict(
                triton.backends.backends, {"cpu": object()}, clear=True
            ):
                with self.assertRaisesRegex(RuntimeError, "requires a RISC-V host"):
                    triton_utils.get_triton_cpu_backend(require_riscv=True)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_explicit_gpu_provider(self):
        import triton.backends

        import torch
        from torch._inductor import config
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.runtime import triton_helpers
        from torch._inductor.runtime.hints import DeviceProperties
        from torch._inductor.utils import get_current_backend

        drivers = {name: mock.Mock() for name in ("amd", "nvidia")}
        with (
            mock.patch.dict(triton.backends.backends, drivers, clear=True),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(triton_helpers.triton.runtime, "driver") as active,
        ):
            for name, hip in (("amd", "7.0"), ("nvidia", None)):
                with (
                    mock.patch.object(torch.version, "hip", hip),
                    config.patch(triton_riscv=name),
                ):
                    self.assertEqual(get_current_backend("cuda"), "triton")
                    self.assertEqual(
                        TritonKernel.gen_driver_setup("cuda"),
                        f"triton_helpers.set_driver_to_gpu({name!r})",
                    )
                    triton_helpers.set_driver_to_gpu(name)
                    active.set_active.assert_called_with(drivers[name].driver())
                    target_name, arch, warp = (
                        ("hip", "gfx942", 64) if hip else ("cuda", 90, 32)
                    )
                    props = DeviceProperties.create(torch.device("cpu"))._replace(
                        type=target_name, warp_size=warp, triton_backend=name
                    )
                    target = triton_helpers.get_compiler_target(props, arch)
                    self.assertEqual(
                        (target.backend, target.arch, target.warp_size),
                        (target_name, arch, warp),
                    )
                    other = "amd" if name == "nvidia" else "nvidia"
                    with self.assertRaisesRegex(RuntimeError, "matching GPU"):
                        triton_utils.validate_triton_provider(other)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_template_meta_hook_with_provider(self):
        import torch
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.codegen.triton_utils import inductor_meta_for_device
        from torch._inductor.runtime.hints import DeviceProperties

        props = DeviceProperties.create(torch.device("cpu"))._replace(
            triton_backend="riscv"
        )

        def extension_hook():
            return TritonKernel.inductor_meta_common()

        with mock.patch.object(
            triton_utils, "triton_hash_with_backend", return_value="hash"
        ) as hasher:
            self.assertEqual(
                inductor_meta_for_device(extension_hook, props)["backend_hash"], "hash"
            )
            hasher.assert_called_once_with("riscv")
            extension_hook()
            hasher.assert_called_with()

    def _run_triton_backend_load_failure(self, exc, env):
        driver_mod = importlib.import_module("triton.runtime.driver")
        fake_driver = SimpleNamespace(
            active=SimpleNamespace(get_current_target=mock.Mock(side_effect=exc))
        )

        triton_utils.triton_backend.cache_clear()
        try:
            with (
                mock.patch.object(driver_mod, "driver", fake_driver),
                mock.patch.dict(os.environ, env),
            ):
                if "TRITON_CACHE_DIR" not in env:
                    os.environ.pop("TRITON_CACHE_DIR", None)
                cache_dir = triton_utils._triton_cache_dir_for_error_message()
                with self.assertRaises(ImportError) as cm:
                    triton_utils.triton_backend()
        finally:
            triton_utils.triton_backend.cache_clear()

        return str(cm.exception), cache_dir

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_triton_backend_reports_noexec_cache_dir(self):
        for exc_type in (ImportError, OSError):
            with self.subTest(exc_type=exc_type):
                msg, _ = self._run_triton_backend_load_failure(
                    exc_type(
                        "/noexec/triton/hash/cuda_utils.so: "
                        "failed to map segment from shared object"
                    ),
                    {"TRITON_CACHE_DIR": "/noexec/triton"},
                )

                self.assertIn("TRITON_CACHE_DIR=/noexec/triton", msg)
                self.assertIn("noexec", msg)
                self.assertIn("executable filesystem", msg)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_triton_backend_reports_default_cache_dir(self):
        msg, cache_dir = self._run_triton_backend_load_failure(
            ImportError(
                "/default/triton/hash/cuda_utils.so: "
                "failed to map segment from shared object"
            ),
            {},
        )

        self.assertIsNotNone(cache_dir)
        self.assertIn(f"({cache_dir})", msg)
        self.assertIn("noexec", msg)
        self.assertIn("executable filesystem", msg)

    @unittest.skipUnless(triton_utils.has_triton_package(), "requires triton")
    def test_triton_backend_reraises_other_load_errors(self):
        driver_mod = importlib.import_module("triton.runtime.driver")

        for exc_type in (ImportError, OSError):
            fake_driver = SimpleNamespace(
                active=SimpleNamespace(
                    get_current_target=mock.Mock(side_effect=exc_type("other failure"))
                )
            )

            triton_utils.triton_backend.cache_clear()
            try:
                with (
                    self.subTest(exc_type=exc_type),
                    mock.patch.object(driver_mod, "driver", fake_driver),
                ):
                    with self.assertRaisesRegex(exc_type, "other failure"):
                        triton_utils.triton_backend()
            finally:
                triton_utils.triton_backend.cache_clear()


class TestTritonUtilsCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_cuda_tma_device_rejects_rocm_with_cpu_backend(self):
        triton_utils.has_triton_cuda_tma_device.cache_clear()
        self.addCleanup(triton_utils.has_triton_cuda_tma_device.cache_clear)
        with (
            mock.patch.object(triton_utils, "has_triton_package", return_value=True),
            mock.patch.object(
                triton_utils, "has_triton_tma_device", return_value=True
            ) as has_tma,
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.version.hip", "6.3"),
        ):
            self.assertFalse(triton_utils.has_triton_cuda_tma_device())
            has_tma.assert_not_called()

    def test_cuda_tma_device_accepts_hopper(self):
        triton_utils.has_triton_cuda_tma_device.cache_clear()
        self.addCleanup(triton_utils.has_triton_cuda_tma_device.cache_clear)
        with (
            mock.patch.object(triton_utils, "has_triton_package", return_value=True),
            mock.patch.object(
                triton_utils, "has_triton_tma_device", return_value=True
            ) as has_tma,
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            mock.patch("torch.version.hip", None),
        ):
            self.assertTrue(triton_utils.has_triton_cuda_tma_device())
            has_tma.assert_called_once_with()

    def test_datacenter_blackwell_tma_device_capabilities(self):
        cases = {
            (9, 0): False,
            (10, 0): True,
            (10, 3): True,
            (11, 0): True,
            (12, 0): False,
            (12, 1): False,
        }
        self.addCleanup(triton_utils.has_datacenter_blackwell_tma_device.cache_clear)
        for capability, expected in cases.items():
            triton_utils.has_datacenter_blackwell_tma_device.cache_clear()
            with (
                self.subTest(capability=capability),
                mock.patch.object(
                    triton_utils, "has_triton_tma_device", return_value=True
                ),
                mock.patch.object(
                    triton_utils,
                    "has_triton_tensor_descriptor_host_tma",
                    return_value=True,
                ),
                mock.patch("torch.cuda.is_available", return_value=True),
                mock.patch("torch.cuda.get_device_capability", return_value=capability),
                mock.patch("torch.version.hip", None),
            ):
                self.assertEqual(
                    triton_utils.has_datacenter_blackwell_tma_device(), expected
                )


if __name__ == "__main__":
    run_tests()
