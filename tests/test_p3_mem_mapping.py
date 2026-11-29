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


def old_candidates(M, N, K, lanes, spad_per_lane, elem_bytes, n_extra, n_prologue, op_bytes):
    """Independent copy of the part-3a feasibility rule (half the scratchpad), from commit 679dd8c."""
    xb, wb, yb = op_bytes or (elem_bytes,) * 3
    half_spad, half_lane = spad_per_lane * lanes // 2, spad_per_lane // 2
    K = max(K, 8)
    Mp, Np, Kp = mp.pad(M, lanes), mp.pad(N, lanes), mp.pad(K, lanes)
    rng = lambda X, Xp: [d * lanes for d in mp._divisors(Xp // lanes)] if X > lanes else [Xp]
    per_lane = lambda a, b: max(a * ((b + lanes - 1) // lanes), 2)
    out = []
    for tk in rng(K, Kp):
        for tm in rng(M, Mp):
            for tn in rng(N, Np):
                used = tm * tk * (1 + n_prologue) * xb + tk * tn * wb + tm * tn * (1 + n_extra) * yb
                lane = (per_lane(tk, tn) * wb + per_lane(tm * (1 + n_prologue), tk) * xb
                        + per_lane(tm * (1 + n_extra), tn) * yb)
                if used < half_spad and lane < half_lane:
                    out.append((used, mp.Tile(tm, tn, tk)))
    return out


class TestMemMapping(unittest.TestCase):
    def test_default_db_equals_current_rule(self):
        for s in shapes():
            for lanes in (32, 64, 128):
                for ob in (None, (1, 1, 4)):
                    for ne, npro in ((0, 0), (1, 1)):
                        ref = old_candidates(*s, lanes, 32768, 4, ne, npro, ob)
                        kw = dict(op_bytes=ob, n_extra=ne, n_prologue=npro)
                        self.assertEqual(mp.candidates(*s, lanes, 32768, 4, **kw), ref)
                        self.assertEqual(mp.candidates(*s, lanes, 32768, 4, db=(True,) * 3, **kw), ref)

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

    def test_nodb_bytes_value_uses_out_bytes(self):
        t = mp.Tile(512, 256, 256)
        M, N, K = 968, 2048, 2048
        db = (True, True, False)
        self.assertEqual(mp.nodb_bytes(M, N, K, t, db, (1, 1, 4)), 4 * M * N)
        self.assertEqual(mp.nodb_bytes(M, N, K, t, db, (1, 1, 4), out_bytes=1), M * N)
        db = (False, True, False)
        self.assertEqual(mp.nodb_bytes(M, N, K, t, db, (1, 1, 4), out_bytes=1), M * K * 8 + M * N)


if __name__ == "__main__":
    unittest.main()
