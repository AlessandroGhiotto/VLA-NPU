"""Part 3a: design sweep over quantization schemes (src/p3_quant/dse_quant.py).

The sweep runs once per test run (module cache, like tests/test_dse.py) and writes no file."""
import csv
import os
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"), str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse_quant as DQ  # noqa: E402
import formats as F  # noqa: E402
import hw_cost as H  # noqa: E402
import realtime as R  # noqa: E402
import stages as ST  # noqa: E402

_CACHE = {}


def DESIGNS():
    """Designs of the full sweep, computed once per test run, without DSE_TIME_MARGIN."""
    if not _CACHE:
        margin = os.environ.pop("DSE_TIME_MARGIN", None)
        try:
            space = DQ.sweep()
            _CACHE["designs"] = DQ.best_designs(space)
            _CACHE["by_scheme"] = DQ.best_by_scheme(space)
            _CACHE["by_vec"] = DQ.best_by_vec(space)
        finally:
            if margin is not None:
                os.environ["DSE_TIME_MARGIN"] = margin
    return _CACHE["designs"]


def key(r):
    return (r["model"], r["point"], int(r["k"]), r["design"])


CHECKED = ("feasible", "area_mm2", "s2_ms", "s1_ms", "s2_clock_ghz", "s1_clock_ghz", "power_w")
LABEL = re.compile(r"^(\d+)x\d+ (.+) vec x(\d) ([\d.]+) MB ([\d.]+) GB/s (\w+)$")


class Regression(unittest.TestCase):
    def test_part2_sets_equal_part2_designs(self):
        with (REPO / "results" / "p2_dse" / "designs.csv").open() as fh:
            ref = list(csv.DictReader(fh))
        got = [{k: str(v) for k, v in r.items()} for r in DESIGNS()]
        for p3set, p2set in (("part 2 (no conversions)", "int8 allowed"), ("bf16 at least", "bf16 at least")):
            a = {key(r): r for r in ref if r["precisions"] == p2set}
            b = {key(r): r for r in got if r["scheme_set"] == p3set and "common" not in r["point"]}
            self.assertEqual(set(a), set(b))
            for kk, ra in a.items():
                for col in CHECKED:
                    if col not in ra or (ra[col] == "" and col != "feasible"):
                        continue
                    with self.subTest(set=p3set, design=kk, col=col):
                        if col == "feasible":
                            self.assertEqual(ra[col], b[kk][col])
                        else:
                            self.assertEqual(float(ra[col]), float(b[kk][col]))


class CommonDeadline(unittest.TestCase):
    def test_common_points(self):
        pts = {(r["model"], r["point"], r["budget_ms"]) for r in DESIGNS() if "common" in r["point"]}
        self.assertEqual(pts, {("SmolVLA", "s = 3 (100 ms, common)", 100), ("π0.5", "s = 5 (100 ms, common)", 100)})


class Sets(unittest.TestCase):
    def test_one_per_npu_same_scheme(self):
        for r in DESIGNS():
            if r["scheme_set"] == "all schemes, one per NPU" and r["feasible"] and r["design"].startswith("one NPU"):
                self.assertEqual(r["s2_scheme"], r["s1_scheme"])

    def test_all_schemes_exclude_part2_int8(self):
        n = 0
        for r in DESIGNS():
            if r["scheme_set"].startswith("all schemes") and r["feasible"]:
                n += 1
                self.assertNotIn("int8 (part 2)", (r["s2_scheme"], r["s1_scheme"]))
        self.assertGreater(n, 0)
        self.assertNotIn("int8 (part 2)", DQ.SCHEME_SETS["all schemes, mixing"][0])
        self.assertEqual(len(DQ.SCHEME_SETS["all schemes, one per NPU"][0]), len(F.SCHEMES) - 1)

    def test_supported_set(self):
        rows = [r for r in DESIGNS() if r["scheme_set"] == "supported schemes, mixing"]
        self.assertTrue(any(r["feasible"] for r in rows))
        for r in rows:
            if r["feasible"]:
                self.assertTrue({r["s2_scheme"], r["s1_scheme"]} <= set(F.SUPPORTED))
        self.assertFalse(any("static" in s or "attn-int8" in s for s in F.SUPPORTED))

    def test_part2_sets_vec1_and_schemes(self):
        allowed = {"part 2 (no conversions)": {"fp32", "bf16", "int8 (part 2)"}, "bf16 at least": {"fp32", "bf16"}}
        for r in DESIGNS():
            if r["scheme_set"] in allowed and r["feasible"]:
                self.assertEqual(str(r["vec_mult"]), "1")
                self.assertIn(r["s2_scheme"], allowed[r["scheme_set"]])
                self.assertIn(r["s1_scheme"], allowed[r["scheme_set"]])

    def test_mixing_not_larger_than_one_per_npu(self):
        by = {}
        for r in DESIGNS():
            by.setdefault(key(r), {})[r["scheme_set"]] = r
        n = 0
        for kk, d in by.items():
            a, b = d["all schemes, mixing"], d["all schemes, one per NPU"]
            if a["feasible"] and b["feasible"]:
                n += 1
                self.assertLessEqual(a["area_mm2"], b["area_mm2"], kk)
            if b["feasible"]:
                self.assertTrue(a["feasible"], kk)
        self.assertGreater(n, 0)

    def test_columns(self):
        r = next(r for r in DESIGNS() if r["feasible"])
        for c in ("scheme_set", "s2_scheme", "s1_scheme", "vec_mult", "link_mb_s", "area_mm2", "power_w"):
            self.assertIn(c, r)
        self.assertNotIn("precisions", r)


class Summaries(unittest.TestCase):
    """by_scheme / vec_width are the same selection with one scheme / one vector width forced."""

    @staticmethod
    def _min_area(rows, kf):
        out = {}
        for r in rows:
            a = float(r["area_mm2"]) if r["feasible"] else float("inf")
            out[kf(r)] = min(a, out.get(kf(r), float("inf")))
        return out

    def test_by_scheme_minimum_equals_one_per_npu(self):
        DESIGNS()
        kf = lambda r: key(r) + (r["reuse"],)
        rows = [r for r in _CACHE["by_scheme"] if r["scheme"] != "int8 (part 2)"]
        got = self._min_area(rows, kf)
        ref = self._min_area([r for r in DESIGNS() if r["scheme_set"] == "all schemes, one per NPU"], kf)
        self.assertEqual(got.keys(), ref.keys())
        for k_ in ref:
            if k_[3].startswith("two"):     # "one per NPU": each of two NPUs picks its own scheme, so >=
                self.assertGreaterEqual(got[k_] + 0.006, ref[k_])
            else:
                self.assertAlmostEqual(got[k_], ref[k_], places=2)
        self.assertTrue(any(r["scheme"] == "int8 (part 2)" for r in _CACHE["by_scheme"]))

    def test_vec_width_minimum_equals_mixing(self):
        DESIGNS()
        kf = lambda r: key(r) + (r["reuse"],)
        got = self._min_area(_CACHE["by_vec"], kf)
        mixing = [r for r in DESIGNS() if r["scheme_set"] == "all schemes, mixing"]
        ref = self._min_area(mixing, kf)
        self.assertEqual(got.keys(), ref.keys())
        mixed = {kf(r) for r in mixing if r["feasible"] and "/" in str(r["vec_mult"])}
        for k_ in ref:
            if k_ in mixed:                 # S2 and S1 on different widths: a fixed width cannot be smaller
                self.assertGreaterEqual(got[k_] + 0.006, ref[k_])
            else:
                self.assertAlmostEqual(got[k_], ref[k_], places=2)


class Area(unittest.TestCase):
    MIX = ("W8A16", "W8A8 static attn-int8 rescale-array")

    def test_pair_area_charges_dual_pe(self):
        s2, s1 = (F.SCHEMES[n] for n in self.MIX)
        self.assertNotEqual(s2.mac_formats, s1.mac_formats)
        a = DQ.pair_area(64, 64, 51.2, 2, *self.MIX)
        ref = (64 * 64 * H.EN["pe_mm2"]["int8+bf16"] + 2 * 64 * H.EN["lane_mm2"]
               + 64 * 64 / 1024 * H.EN["sram_mm2_per_mb"] + 51.2 / 12.8 * H.EN["dram_phy_mm2_per_12_8_gbs"]
               + 64 * H.EN["rescale_lane_mm2"] + 64 * H.EN["dequant_lane_mm2"])
        self.assertAlmostEqual(a, ref, places=12)

    def test_pair_area_invalid_union(self):
        self.assertIsNone(DQ.pair_area(64, 64, 51.2, 1, "fp32", "W8A16"))

    def test_mixed_rows_charged_union(self):
        """Every mixed one-NPU design row is charged the union of both schemes' MAC formats and units."""
        for r in DESIGNS():
            if not (r["feasible"] and r["design"].startswith("one NPU") and r["s2_scheme"] != r["s1_scheme"]):
                continue
            s2, s1 = F.SCHEMES[r["s2_scheme"]], F.SCHEMES[r["s1_scheme"]]
            m = LABEL.match(r["s2_engine"])
            N, vec, mb, bw = int(m[1]), int(m[3]), float(m[4]), float(m[5])
            spad = round(mb * 1024 / N)
            union = s2.mac_formats | s1.mac_formats
            a = H.npu_area(N, spad, bw, vec, union, s2.rescale_unit or s1.rescale_unit,
                           s2.dequantizer or s1.dequantizer)
            with self.subTest(row=key(r), set=r["scheme_set"]):
                self.assertAlmostEqual(r["area_mm2"], round(a, 2), places=6)
                if s2.mac_formats != s1.mac_formats:
                    self.assertEqual(union, frozenset({"int8", "bf16"}))


class ClosedForm(unittest.TestCase):
    def test_time_equals_direct_sum(self):
        prm = CM.load_params()
        for scheme in ("bf16", "W8A8 static attn-int8 rescale-vector", "W4A16"):
            for vec in (1, 4):
                key_, system, N, spad, pol, bw, f = "pi05", "S1", 64, 64, "min_traffic", 25.6, 0.75
                arrs = DQ.kernel_arrays(key_, system, N, spad, scheme, pol)
                got = DQ.system_time(arrs, bw, f, vec)
                hw = CM.Hardware(N, spad << 10, bw, f, DQ.elem_bytes(scheme), pol, {}, False, vec_lanes=vec * N)
                ref = sum(CM.kernel_cost(k, hw, prm)["cycles"] * mult / (f * 1e9)
                          for st, (ks, mult) in ST.stage_kernels_q(key_, scheme).items()
                          if R.stage_systems(key_)[st] == system for k in ks)
                with self.subTest(scheme=scheme, vec=vec):
                    self.assertAlmostEqual(got / ref, 1.0, places=9)

    def test_energy_equals_system_energy_q(self):
        prm = CM.load_params()
        scheme, key_, system, N, spad, pol = "W4A16", "smolvla", "S2", 64, 128, "heuristic"
        arrs = DQ.kernel_arrays(key_, system, N, spad, scheme, pol)
        hw = CM.Hardware(N, spad << 10, 1.0, 1.0, DQ.elem_bytes(scheme), pol, {}, False)
        kr = [(k, mult) for st, (ks, mult) in ST.stage_kernels_q(key_, scheme).items()
              if R.stage_systems(key_)[st] == system for k in ks]
        for f in (0.5, 1.5):
            ref = H.system_energy_q(kr, F.SCHEMES[scheme], N, f, hw, prm)
            self.assertAlmostEqual(DQ.system_energy(arrs, f) / ref, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
