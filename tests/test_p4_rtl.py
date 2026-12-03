"""Runs the cocotb RTL testbenches (hw/tb) from the project's unittest suite.

Skipped when the RTL toolchain is missing: hw/.venv (cocotb, pytest) or Verilator on PATH
(`source external/oss-cad-suite/environment`). See hw/README.md.
"""
import shutil
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTEST = REPO / "hw" / ".venv" / "bin" / "pytest"


@unittest.skipUnless(PYTEST.exists() and shutil.which("verilator"),
                     "RTL toolchain not installed (hw/.venv or verilator missing)")
class TestRTL(unittest.TestCase):
    def test_cocotb_testbenches_pass(self):
        r = subprocess.run([str(PYTEST), "hw/tb", "-q"], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-4000:] + r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
