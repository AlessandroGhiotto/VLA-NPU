import csv
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "p2_dse"))
import dse  # noqa: E402

_CACHE = []


def ROWS():
    """Designs of the sweep, computed once per test run without writing any file (DSE_TIME_MARGIN unset)."""
    if not _CACHE:
        margin = os.environ.pop("DSE_TIME_MARGIN", None)
        try:
            _CACHE.extend(dse.best_designs(dse.sweep()))
        finally:
            if margin is not None:
                os.environ["DSE_TIME_MARGIN"] = margin
    return _CACHE


NAMES = {"one NPU, k = 1", "one NPU, S2 every k", "two NPUs, S2 every k"}


class DseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # in memory only: the test run must not rewrite the committed results
        cls._margin = os.environ.pop("DSE_TIME_MARGIN", None)
        cls.rows = [{k: str(v) for k, v in r.items()} for r in ROWS()]

    @classmethod
    def tearDownClass(cls):
        if cls._margin is not None:
            os.environ["DSE_TIME_MARGIN"] = cls._margin

    def sel(self, **kw):
        return [r for r in self.rows if all(r[k] == v for k, v in kw.items())]

    def test_design_names(self):
        self.assertEqual({r["design"] for r in self.rows}, NAMES)

    def test_no_two_npu_at_k1(self):
        self.assertEqual(self.sel(design="two NPUs, S2 every k", k="1"), [])

    def test_one_npu_k1_only_at_k1(self):
        self.assertEqual({r["k"] for r in self.sel(design="one NPU, k = 1")}, {"1"})
        self.assertNotIn("1", {r["k"] for r in self.sel(design="one NPU, S2 every k")})

    def test_k_values(self):
        for model in {r["model"] for r in self.rows}:
            for point in {r["point"] for r in self.sel(model=model)}:
                ks = {int(r["k"]) for r in self.sel(model=model, point=point, design="two NPUs, S2 every k")}
                m = next(v for v in dse.RT.MODELS.values() if v["name"] == model)
                self.assertEqual(ks, set(dse.RT.k_values(m)) - {1})

    def test_groot_target_point(self):
        points = {r["point"] for r in self.sel(model="GR00T N1.7")}
        self.assertEqual(points, {"s = 8", "s = 3 (10 Hz)"})

    def test_infeasible_written(self):
        for r in self.rows:
            self.assertIn(r["feasible"], ("True", "False"))
            if r["feasible"] == "True":
                float(r["area_mm2"])

    def test_link_scales_with_precision(self):
        rows = [r for r in self.sel(model="π0.5", precisions="int8 allowed", k="8",
                                    design="two NPUs, S2 every k", feasible="True")
                if " int8 " in r["s2_engine"]]
        self.assertTrue(rows)
        for r in rows:
            self.assertAlmostEqual(float(r["link_mb_s"]), 2 * 18 * 968 * 256 / (8 * 0.5) / 1e6, delta=0.01)

    def test_pi05_k8_cheaper_than_k1(self):
        base = dict(model="π0.5", precisions="int8 allowed", feasible="True")
        k1 = self.sel(design="one NPU, k = 1", **base)
        k8 = self.sel(design="one NPU, S2 every k", k="8", **base)
        self.assertTrue(k1 and k8)
        self.assertLessEqual(float(k8[0]["area_mm2"]), float(k1[0]["area_mm2"]))


    def test_feasible_rows_satisfy_constraints(self):
        by_name = {m["name"]: m for m in dse.RT.MODELS.values()}
        n = 0
        for r in self.rows:
            if r["feasible"] != "True":
                continue
            m = by_name[r["model"]]
            for point, mp in dse.operating_points(m):
                if point == r["point"]:
                    m = mp
                    break
            else:
                self.fail(f"unknown point {r['point']}")
            t2, t1, k = float(r["s2_ms"]) / 1e3, float(r["s1_ms"]) / 1e3, int(r["k"])
            ok = dse.RT.two_npu_ok if r["design"] == "two NPUs, S2 every k" else dse.RT.one_npu_ok
            self.assertTrue(ok(m, t2, t1, k), (r["model"], r["point"], r["design"], k))
            n += 1
        self.assertGreater(n, 0)


class KTrainedRows(unittest.TestCase):
    def test_ticvla_k20_rows(self):
        rows = [r for r in map(lambda d: {k: str(v) for k, v in d.items()}, ROWS()) if r["model"] == "TIC-VLA" and r["k"] == "20"]
        self.assertEqual({r["design"] for r in rows}, {"one NPU, S2 every k", "two NPUs, S2 every k"})


if __name__ == "__main__":
    unittest.main()
