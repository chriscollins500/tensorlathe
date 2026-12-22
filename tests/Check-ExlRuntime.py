"""Reject unmatched EXL runtimes before activating their import path."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
import deployment_language as deployment


class Exl(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.backend = Path(temp.name).resolve()
        self.packages = self.backend / "packages"
        self.enterContext(patch.dict(os.environ, MFC_EXL_DIRECTORY=temp.name))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))

    def stage(self, version):
        for name in ("exllamav2/__init__.py", "exllamav2_ext.pyd", "exllamav3/__init__.py",
                     "triton/runtime/tcc/tcc.exe", "exllamav3-1.7.5+cu132.torch2.13.0.dist-info/METADATA",
                     "torchvision-0.28.0+cu132.dist-info/METADATA", "triton_windows-3.8.0.post29.dist-info/METADATA",
                     f"torch-{version}.dist-info/METADATA"):
            path = self.packages / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.name == "METADATA":
                package, release = path.parent.name.removesuffix(".dist-info").split("-", 1)
                path.write_text(f"Name: {package}\nVersion: {release}\n", encoding="utf-8")
            else:
                path.touch()

    def test_current(self):
        self.stage("2.13.0+cu132")
        for encoding in ("exl2", "exl3"):
            deployment.configure(encoding)
            self.assertEqual(sys.path[0], str(self.packages))

    def test_legacy(self):
        self.stage("2.9.0+cu128")
        for encoding in ("exl2", "exl3"):
            with self.assertRaisesRegex(RuntimeError, "EXL"):
                deployment.configure(encoding)
            self.assertNotIn(str(self.packages), sys.path)

    def test_mismatched_metadata(self):
        self.stage("2.13.0+cu132")
        for key in ("torch", "torchvision", "exllamav3", "triton_windows"):
            path = next(self.packages.glob(f"{key}-*.dist-info/METADATA"))
            original = path.read_bytes()
            for changed in (original.replace(b"Name: ", b"Name: unknown-"), original.replace(b"Version: ", b"Version: 9")):
                with self.subTest(key=key, changed=changed), patch.object(sys, "path", sys.path.copy()):
                    path.write_bytes(changed)
                    with self.assertRaisesRegex(RuntimeError, "EXL"):
                        deployment.configure("exl3")
                    self.assertNotIn(str(self.packages), sys.path)
                    path.write_bytes(original)

    def test_extra_torch(self):
        self.stage("2.13.0+cu132")
        self.stage("2.9.0+cu128")
        with self.assertRaisesRegex(RuntimeError, "EXL"):
            deployment.configure("exl2")


if __name__ == "__main__":
    unittest.main()
