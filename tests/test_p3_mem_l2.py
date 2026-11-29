"""Part 3b task 5: L2 pinning plan."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src" / "p3_mem"), str(REPO / "src" / "p3_quant"), str(REPO / "src" / "p2_dse"),
                str(REPO / "src" / "common")]
import cost_model as CM  # noqa: E402
import dse_quant as DQ  # noqa: E402
import hierarchy as HI  # noqa: E402
import realtime as RT  # noqa: E402

SCHEME = "W8A8 static attn-int8 rescale-vector"
PRM = CM.load_params(REPO / "configs" / "p3" / "cost_params_fill.json")


def hw64(kb=64):
    return CM.Hardware(64, kb << 10, 51.2, 1.0, DQ.elem_bytes(SCHEME), "heuristic", {}, False)


class L2Plan(unittest.TestCase):
    def test_tiny_l2_equals_no_l2(self):
        hw = hw64()
        for key in ("smolvla", "pi05", "robodual"):
            items = HI.l2_items(key, SCHEME, SCHEME)
            self.assertEqual(HI.l2_plan(items, 0.0), frozenset())
            plan = HI.l2_plan(items, 0.001)
            # an item smaller than 1 KB (a bias) may fit; nothing else does
            self.assertTrue(all(i["bytes"] <= 0.001 * 2 ** 20 for i in items if set(i["keys"]) & plan))
            for system in ("S1", "S2"):
                rows = HI.kernel_rows(key, system, SCHEME, hw, PRM, HI.LEVELS["checked"])
                t0 = HI.system_time_l2(HI.split_rows(rows, frozenset()), 64, 51.2, 1.0, PRM)
                off = sum(r["reps"] * HI.row_cycles(r, hw, PRM) for r in rows) / 1e9
                self.assertAlmostEqual(t0, off, delta=1e-12 * off)
                t1 = HI.system_time_l2(HI.split_rows(rows, HI.l2_plan([i for i in items if i["bytes"] > 1100], 0.001)),
                                       64, 51.2, 1.0, PRM)
                self.assertEqual(t1, t0)  # plan empty: identical rows, identical sum

    def test_pinned_rereads_go_to_l2(self):
        hw = hw64(16)
        rows = HI.kernel_rows("robodual", "S1", SCHEME, hw, PRM, HI.LEVELS["checked"])
        items = [i for i in HI.l2_items("robodual", SCHEME, SCHEME) if i["stage"] == "spec_denoise"]
        plan = HI.l2_plan(items, 16)
        self.assertTrue(plan)
        tot_by = 0.0
        for r in rows:
            if r["stage"] != "spec_denoise":
                continue
            for n, v in r["by_buffer"].items():
                if ("spec_denoise", n) in plan:
                    tot_by += v
        dram, l2 = HI.split_bytes(rows, plan)
        self.assertAlmostEqual(sum(l2[j] for j, r in enumerate(rows) if r["stage"] == "spec_denoise"), tot_by,
                               delta=1e-6 * tot_by)
        for j, r in enumerate(rows):
            self.assertAlmostEqual(dram[j] + l2[j], r["bytes"], delta=1e-6 * max(r["bytes"], 1))
        self.assertGreater(tot_by, 0)
        # at least one pinned weight is re-read by tiling: its pinned traffic exceeds its size
        self.assertTrue(any(r["by_buffer"].get(n, 0) > i["bytes"] * 1.01 for r in rows for i in items
                            for n in [i["name"].split("/")[1]] if i["keys"][0] in plan and r["stage"] == i["stage"]))

    def test_s1_items_first(self):
        items = HI.l2_items("pi05", SCHEME, SCHEME)
        itf = [i for i in items if i.get("interface")]
        self.assertEqual(len(itf), 36)
        self.assertAlmostEqual(sum(i["bytes"] for i in itf), RT.MODELS["pi05"]["interface_elems"], delta=1e-6)
        mb = sum(i["bytes"] for i in itf) / 2 ** 20
        plan = HI.l2_plan(items, mb + 0.5)            # room for the interface and a little more
        for i in itf:
            self.assertTrue(set(i["keys"]) <= plan)
        s2_weights = [i for i in items if i["system"] == "S2"]
        self.assertFalse(any(set(i["keys"]) <= plan for i in s2_weights if i["bytes"] > 0.5 * 2 ** 20))

    def test_plan_fits(self):
        for key in RT.MODELS:
            items = HI.l2_items(key, SCHEME, SCHEME)
            for mb in (1, 4, 16, 32):
                plan = HI.l2_plan(items, mb)
                used = sum(i["bytes"] for i in items if set(i["keys"]) <= plan)
                self.assertLessEqual(used, mb * 2 ** 20)

    def test_fill_split_sums(self):
        hw = hw64(256)
        for lvl in ("checked", "all"):
            for key in ("pi05", "smolvla"):
                for system in ("S1", "S2"):
                    for r in HI.kernel_rows(key, system, SCHEME, hw, PRM, HI.LEVELS[lvl]):
                        self.assertAlmostEqual(sum(r["fill_by"].values()), r["fill_bytes"],
                                               delta=1e-6 * max(r["fill_bytes"], 1))

    def test_pinning_does_not_slow(self):
        hw = hw64()
        items = HI.l2_items("pi05", SCHEME, SCHEME)
        rows = HI.kernel_rows("pi05", "S1", SCHEME, hw, PRM, HI.LEVELS["checked"])
        t0 = HI.system_time_l2(HI.split_rows(rows, frozenset()), 64, 51.2, 1.0, PRM)
        t16 = HI.system_time_l2(HI.split_rows(rows, HI.l2_plan(items, 16)), 64, 51.2, 1.0, PRM)
        self.assertLess(t16, t0)


class InterfaceBytes(unittest.TestCase):
    def test_matched_interface_equals_interface_elems(self):
        """The S2 -> S1 tensors matched by hierarchy.interface_pairs add up to interface_elems (1 byte per element
        scheme), except GR00T, whose matched tensors are 1536 elements larger (named exception)."""
        extra = {"groot": 1536}
        for key in RT.MODELS:
            items = HI.l2_items(key, SCHEME, SCHEME)
            got = sum(i["bytes"] for i in items if i.get("interface"))
            self.assertAlmostEqual(got, RT.MODELS[key]["interface_elems"] + extra.get(key, 0), delta=1e-6, msg=key)


class FillNodbDisjoint(unittest.TestCase):
    """A single-buffered operand's loads are all in nodb, so it has no fill (task 11 ruling 1)."""

    def test_fill_by_and_nodb_by_disjoint(self):
        n_nodb = 0
        for scheme in (SCHEME, "bf16", "W4A16"):
            hw = CM.Hardware(64, 64 << 10, 51.2, 1.0, DQ.elem_bytes(scheme), "min_traffic_any_db", {}, False)
            for lvl in ("checked", "all"):
                for key in ("pi05", "smolvla"):
                    for system in ("S1", "S2"):
                        for r in HI.kernel_rows(key, system, scheme, hw, PRM, HI.LEVELS[lvl]):
                            for n, v in r["nodb_by"].items():
                                if v > 0:
                                    n_nodb += 1
                                    self.assertEqual(r["fill_by"].get(n, 0), 0, (key, system, r["stage"], r["idx"], n))
                            self.assertAlmostEqual(sum(r["fill_by"].values()), r["fill_bytes"],
                                                   delta=1e-6 * max(r["fill_bytes"], 1))
        self.assertGreater(n_nodb, 0)

if __name__ == "__main__":
    unittest.main()
