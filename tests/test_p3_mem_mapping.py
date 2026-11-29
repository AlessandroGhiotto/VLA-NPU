import csv
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "common"))
import mapping as mp


def shapes(n=20):
    seen = []
    with open(os.path.join(ROOT, "results", "gemm_shapes.csv")) as f:
        for r in csv.DictReader(f):
            s = (int(r["M"]), int(r["N"]), int(r["K"]))
            if s not in seen:
                seen.append(s)
    return seen[:n]


class TestMemMapping(unittest.TestCase):
    def test_default_db_equals_current_rule(self):
        for s in shapes():
            for lanes in (32, 64, 128):
                for ob in (None, (1, 1, 4)):
                    a = mp.candidates(*s, lanes, 32768, 4, op_bytes=ob)
                    b = mp.candidates(*s, lanes, 32768, 4, op_bytes=ob, db=(True,) * 3)
                    self.assertEqual(a, b)

    def test_single_buffer_admits_larger_tile(self):
        M, N, K, lanes, spad, ob = 968, 16384, 2048, 64, 32768, (1, 1, 4)
        base = mp.min_traffic_tile(M, N, K, lanes, spad, op_bytes=ob, out_bytes=1)
        tile, db = mp.min_traffic_any_db(M, N, K, lanes, spad, op_bytes=ob, out_bytes=1)
        tr = lambda t: sum(mp.dram_bytes(M, N, K, t, op_bytes=(1, 1, 1)).values())
        self.assertLess(tr(tile), tr(base))
        self.assertIn(False, db)

    def test_nodb_bytes_zero_when_all_db(self):
        t = mp.Tile(64, 64, 64)
        self.assertEqual(mp.nodb_bytes(968, 2048, 2048, t, (True,) * 3, (1, 1, 4)), 0.0)
        self.assertGreater(mp.nodb_bytes(968, 2048, 2048, t, (True, True, False), (1, 1, 4)), 0.0)


if __name__ == "__main__":
    unittest.main()
