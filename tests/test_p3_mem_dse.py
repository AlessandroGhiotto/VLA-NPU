"""Part 3b task 11: design sweep with the memory hierarchy (src/p3_mem/dse_mem.py).

The sweeps run once per test run (module cache, like tests/test_p3_dse.py) and write no file. Level "off" covers
every model; the levels "checked" / "all" run on a subset of models to keep the suite short (MON_MODELS)."""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_mem"), str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"),
                str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse_mem as DM  # noqa: E402
import dse_quant as DQ  # noqa: E402
import hierarchy as HI  # noqa: E402
import hw_cost as H  # noqa: E402
import realtime as RT  # noqa: E402
from formats import SCHEMES, SUPPORTED  # noqa: E402

MON_MODELS = ("smolvla", "ticvla_lean")
_CACHE = {}


def _no_margin(fn):
    margin = os.environ.pop("DSE_TIME_MARGIN", None)
    try:
        return fn()
    finally:
        if margin is not None:
            os.environ["DSE_TIME_MARGIN"] = margin


def OFF():
    if "off" not in _CACHE:
        def run():
            space = DM.sweep(levels=("off",))
            return space, DM.best_designs(space)
        _CACHE["off"] = _no_margin(run)
    return _CACHE["off"]


def FULL():
    if "full" not in _CACHE:
        def run():
            space = DM.sweep(models=MON_MODELS, levels=("checked", "all"))
            return space, DM.best_designs(space)
        _CACHE["full"] = _no_margin(run)
    return _CACHE["full"]


def key(r):
    return (r["model"], r["point"], int(r["k"]), r["design"])


class OffEquals3a(unittest.TestCase):
    def test_off_equals_3a(self):
        space, designs = OFF()
        ref = _no_margin(lambda: DQ._best(DM.rows_3a(space), True))
        got = {key(r): r for r in designs if r["level"] == "off" and r["options"] == ""}
        a = {key(r): r for r in ref}
        self.assertEqual(set(a), set(got))
        self.assertEqual({k[0] for k in a}, {m["name"] for m in RT.MODELS.values()})
        for kk, ra in a.items():
            for col in ("feasible", "area_mm2", "s2_ms", "s1_ms"):
                if col != "feasible" and not ra["feasible"]:
                    continue
                with self.subTest(design=kk, col=col):
                    self.assertEqual(ra[col], got[kk][col])

    def test_off_times_equal_3a_kernel_arrays(self):
        """Level off reproduces part 3a's per-system times (dse_quant's kernel arrays at vector width 1)."""
        space, _ = OFF()
        for key_ in ("smolvla", "robodual"):
            for system in ("S2", "S1"):
                for N, spad, s, pol in ((64, 64, "bf16", "heuristic"), (128, 128, "W4A16", "min_traffic"),
                                        (32, 256, "W8A8 static attn-int8 rescale-array", "min_traffic")):
                    arrs = DQ._compute_arrays(key_, system, N, spad, s, pol)
                    for bw in (12.8, 102.4):
                        for f in (0.5, 1.5):
                            exp = DQ.system_time(arrs, bw, f, 1)
                            got = space.time_s(key_, (), "off", system, N, spad, pol, s, s, 0, bw, f)
                            with self.subTest(model=key_, system=system, N=N, scheme=s, bw=bw, f=f):
                                self.assertEqual(got, exp)


class Limits(unittest.TestCase):
    def test_default_limits(self):
        """The professor's limits are the default: DRAM about 100 GB/s, L2 8 MB (MEM_BW_MAX, MEM_L2_MAX)."""
        if "MEM_BW_MAX" in os.environ or "MEM_L2_MAX" in os.environ:
            self.skipTest("limits set in the environment")
        self.assertEqual(max(DM.BWS), 102.4)
        self.assertEqual(max(DM.L2_GRID), 8)
        self.assertEqual(DM.OUT.name, "p3_mem")

    def test_supported_schemes_only(self):
        space, designs = FULL()
        sup = {(key(r), r["level"]): r for r in _no_margin(lambda: DM.best_designs(space, supported=True))}
        n = 0
        for r in designs:
            q = sup[(key(r), r["level"])]
            if q["feasible"]:
                n += 1
                self.assertTrue({q["s2_scheme"], q["s1_scheme"]} <= set(SUPPORTED))
                self.assertGreaterEqual(q["area_mm2"], r["area_mm2"] - 1e-9)
        self.assertGreater(n, 0)

    def test_worst_run_meets_deadline(self):
        _, designs = FULL()
        n = 0
        for r in designs:
            if r["design"] == DM.CHIP and r["feasible"]:
                n += 1
                worst = r["s1_ms_alone"] + r["s1_dram_ms"] * r["s2_dram_ms"] / r["s2_ms_alone"]
                self.assertLessEqual(worst, r["budget_ms"] + 0.51, key(r))
        self.assertGreater(n, 0)


class Front(unittest.TestCase):
    def test_search_equals_exhaustive_two_engine_search(self):
        """The non-dominated search returns the least area of every engine pair (SmolVLA, one scheme pair, no L2)."""
        space, designs = FULL()
        import contention as CT
        b = space.bundles[("smolvla", (), "checked")]
        sel = DM._sel_arrays(b, "checked", 1)
        m = RT.MODELS["smolvla"]
        P1, D1 = RT.s1_period(m), RT.s1_deadline(m)
        for k in (2, 8):
            best = np.inf
            for i, s2 in enumerate(DM.MEM_SCHEMES):
                for j, s1 in enumerate(DM.MEM_SCHEMES):
                    a2 = np.array([DM.engine_area(N, sp, s2) for N, sp, _ in b["hws"]])
                    a1 = np.array([DM.engine_area(N, sp, s1) for N, sp, _ in b["hws"]])
                    for bi, bw in enumerate(DM.BWS):
                        t2, m2 = sel["S2"][0][:, i, j, 0, bi][:, :, None, None], sel["S2"][1][:, i, j, 0, bi][:, None, None, None]
                        t1, m1 = sel["S1"][0][:, i, j, 0, bi][None, None], sel["S1"][1][:, i, j, 0, bi][None, None, :, None]
                        ok = (CT.s1_time_worst(t1, m1, t2, m2) <= D1) & (CT.s2_time_stretched(t2, m2, m1, P1) <= k * P1)
                        a = np.where(ok, a2[:, None, None, None] + a1[None, None, :, None] + DM.phy_mm2(bw), np.inf)
                        best = min(best, a.min())
            r = next(r for r in designs if r["model"] == "SmolVLA" and r["point"] == "s = 15" and r["k"] == k
                     and r["design"] == DM.CHIP and r["level"] == "checked")
            self.assertAlmostEqual(r["area_mm2"], best, delta=0.006)


class ChipArea(unittest.TestCase):
    def test_shared_chip_never_cheaper_than_sum_minus_phy(self):
        phy = lambda bw: bw / 12.8 * H.EN["dram_phy_mm2_per_12_8_gbs"]
        for N1, N2, bw, l2 in ((64, 64, 51.2, 0), (128, 32, 12.8, 4), (256, 64, 409.6, 32)):
            e1 = (N1, 64, 1, {"int8"}, True, False)
            e2 = (N2, 128, 1, {"bf16"}, False, True)
            sep = H.npu_area(N1, 64, bw, *e1[2:]) + H.npu_area(N2, 128, bw, *e2[2:])
            chip = H.chip_area([e2, e1], bw, l2)
            self.assertGreaterEqual(chip + 1e-9, sep - phy(bw) + l2 * H.EN["sram_mm2_per_mb"])
            self.assertLess(chip, sep + l2 * H.EN["sram_mm2_per_mb"])
        _, designs = FULL()
        n = 0
        for r in designs:
            if r["design"] == DM.CHIP and r["feasible"]:
                n += 1
                parts = r["s2_engine_area_mm2"] + r["s1_engine_area_mm2"] + r["phy_mm2"] + r["l2_area_mm2"]
                self.assertAlmostEqual(r["area_mm2"], parts, delta=0.02)
                self.assertGreaterEqual(r["s1_ms"], r["s1_ms_alone"])
                self.assertEqual(r["contention_rule"], "fair")
        self.assertGreater(n, 0)


class Levels(unittest.TestCase):
    def test_levels_monotone_in_terms(self):
        """`all` only adds byte-removing terms (prefetch, on-chip int32) to `checked`: never a larger design."""
        _, designs = FULL()
        by = {(key(r), r["level"]): r for r in designs if r["options"] == ""}
        n = 0
        for (kk, lvl), r in by.items():
            if lvl != "checked" or not r["feasible"]:
                continue
            a = by[(kk, "all")]
            with self.subTest(design=kk):
                self.assertTrue(a["feasible"])
                self.assertLessEqual(a["area_mm2"], r["area_mm2"] + 1e-9)
                n += 1
        self.assertGreater(n, 10)

    def test_kinds_per_level(self):
        _, designs = FULL()
        for r in designs:
            if r["level"] == "off":
                self.assertNotEqual(r["design"], DM.CHIP)
            else:
                self.assertNotEqual(r["design"], "two NPUs, S2 every k")

    def test_l2_zero_checked_time_equals_hierarchy(self):
        """A space time at level checked with no L2 equals hierarchy.system_time_l2 on kernel_rows (+ boundary)."""
        for level in ("checked", "all"):
            self._l2_zero(level)

    def _l2_zero(self, level):
        space, _ = FULL()
        prm = DM.params(level)
        for s2, s1 in (("bf16", "bf16"), ("bf16", "W8A8 static attn-int8 rescale-vector")):
            hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, DQ.elem_bytes(s1), "min_traffic_any_db", {}, False)
            rows = HI.kernel_rows("smolvla", "S1", s1, hw, prm, HI.LEVELS[level])
            rows += HI.boundary_rows("smolvla", s2, s1, hw, prm)
            exp = HI.system_time_l2(HI.split_rows(rows, frozenset()), 64, 51.2, 1.0, prm)
            got = space.time_s("smolvla", (), level, "S1", 64, 64, "min_traffic_any_db", s1, s2, 0, 51.2, 1.0)
            self.assertAlmostEqual(got, exp, delta=1e-9 * exp)
            items = HI.l2_items("smolvla", s2, s1)
            plan = HI.l2_plan(items, 4)
            exp4 = HI.system_time_l2(HI.split_rows(rows, plan), 64, 51.2, 1.0, prm)
            got4 = space.time_s("smolvla", (), level, "S1", 64, 64, "min_traffic_any_db", s1, s2, 4, 51.2, 1.0)
            self.assertAlmostEqual(got4, exp4, delta=1e-9 * exp4)
            self.assertLessEqual(got4, got)

    def test_one_npu_no_contention(self):
        _, designs = FULL()
        for r in designs:
            if r["design"].startswith("one NPU") and r["feasible"]:
                self.assertEqual(r["contention_rule"], "")



class PowerObjective(unittest.TestCase):
    """objective="power": the same points are feasible, the power is never higher and the area never lower than
    the least-area design's, at every level and kind (part 3a's two NPUs at level off included)."""

    def check(self, space, by_area):
        by_power = _no_margin(lambda: DM.best_designs(space, objective="power"))
        pw = {(key(r), r["level"], r["options"]): r for r in by_power}
        self.assertEqual(len(pw), len(by_area))
        for r in by_area:
            q = pw[(key(r), r["level"], r["options"])]
            self.assertEqual(q["feasible"], r["feasible"], key(r))
            if r["feasible"]:
                self.assertLessEqual(q["power_w"], r["power_w"] + 0.01, key(r))
                self.assertGreaterEqual(q["area_mm2"], r["area_mm2"] - 0.01, key(r))
        return by_power

    def test_off(self):
        self.check(*OFF())

    def test_checked_all(self):
        space, designs = FULL()
        by_power = self.check(space, designs)
        table = DM.objective_table(designs, by_power)
        self.assertEqual(len(table), sum(1 for r in designs if not r["options"]))

if __name__ == "__main__":
    unittest.main()
