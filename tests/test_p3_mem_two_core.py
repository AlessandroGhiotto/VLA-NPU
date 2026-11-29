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

    def test_timeline_csv_matches_log(self):
        log = ("[x] [info] [Scheduler 1] Kernel 0 execution summary - Started at: 1 cycles, Total compute time: 9 cycles\n"
               "[x] [info] [Scheduler 0] Kernel 2 execution summary - Started at: 20 cycles, Total compute time: 5 cycles\n")
        meta = {"phases": [{"phase": "s1_alone", "first_kernel": 0, "end_kernel": 2},
                           {"phase": "s2_alone", "first_kernel": 2, "end_kernel": 4}]}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "stdout.log").write_text(log)
            (d / "meta.json").write_text(__import__("json").dumps(meta))
            from_log = T.timeline(d)
            T.write_timeline(d)
            (d / "stdout.log").unlink()            # kernels.csv alone must give the same timeline
            self.assertEqual(T.timeline(d), from_log)
            self.assertIn("s2_alone", (d / "kernels.csv").read_text())


if __name__ == "__main__":
    unittest.main()
