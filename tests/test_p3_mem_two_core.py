import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src", "p3_mem"), os.path.join(ROOT, "src", "common")]

import check_two_core as T  # noqa: E402
import parse_togsim  # noqa: E402


class TwoCoreTest(unittest.TestCase):
    def test_kernel_times_keeps_partition(self):
        log = ("[x] [info] [Scheduler 1] Kernel 3 execution summary - Started at: 10 cycles, Total compute time: 5 cycles\n"
               "[x] [info] [Scheduler 0] Kernel 2 execution summary - Started at: 1 cycles, Total compute time: 40 cycles\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stdout.log"
            p.write_text(log)
            ks = parse_togsim.kernel_times(p)
        self.assertEqual(ks[0], {"partition": 1, "kernel": 3, "start": 10, "cycles": 5, "end": 15})
        self.assertEqual(ks[1]["partition"], 0)
        self.assertEqual(ks[1]["end"], 41)

    def test_busy_union_clipped(self):
        self.assertEqual(T._busy([(0, 10), (5, 20), (30, 40)], 2, 35), 18 + 5)
        self.assertEqual(T._busy([], 0, 10), 0)
        self.assertEqual(T._busy([(0, 100)], 10, 20), 10)


if __name__ == "__main__":
    unittest.main()
