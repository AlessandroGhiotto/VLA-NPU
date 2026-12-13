"""Area and energy of the part 3a units (dual-mode PE, rescale unit, dequantizer, wider vector unit).

With vec_mult 1, no units and one MAC format, npu_area equals dse.area; with a uniform scheme system_energy_q equals
dse.system_energy on the same kernels (constants from configs/p2/energy.json, or the file named by ENERGY_PARAMS:
src/common/energy.py)."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "p2_dse"), str(ROOT / "common")]
import cost_model as CM  # noqa: E402
import kernels as KM  # noqa: E402
import energy as EP  # noqa: E402
import realtime as RT  # noqa: E402
from formats import FORMAT_BYTES  # noqa: E402

EN = EP.load_energy()                    # configs/p2/energy.json, or the file named by ENERGY_PARAMS


def pe_area(mac_formats) -> float:
    f = frozenset(mac_formats)
    if len(f) == 1:
        return EN["pe_mm2"][next(iter(f))]
    if f == {"int8", "bf16"}:
        return EN["pe_mm2"]["int8+bf16"]
    raise ValueError(f"no PE area for MAC formats {sorted(f)}")


def npu_area(N, spad_kb, bw, vec_mult, mac_formats, rescale_unit, dequantizer) -> float:
    """mm2: PE array, vector lanes (vec_mult x N), scratchpad, DRAM PHY, plus N lanes per extra unit."""
    return (N * N * pe_area(mac_formats) + vec_mult * N * EN["lane_mm2"] + N * spad_kb / 1024 * EN["sram_mm2_per_mb"]
            + bw / 12.8 * EN["dram_phy_mm2_per_12_8_gbs"]
            + (N * EN["rescale_lane_mm2"] if rescale_unit else 0) + (N * EN["dequant_lane_mm2"] if dequantizer else 0))


def npu_logic(N, vec_mult, mac_formats, rescale_unit, dequantizer) -> float:
    """mm2 of an engine's logic (PEs, vector lanes, rescale and dequantizer lanes): npu_area without SRAM and PHY."""
    return (N * N * pe_area(mac_formats) + vec_mult * N * EN["lane_mm2"]
            + (N * EN["rescale_lane_mm2"] if rescale_unit else 0) + (N * EN["dequant_lane_mm2"] if dequantizer else 0))


def chip_logic(engines) -> float:
    """mm2 of logic of the engines of one chip (chip_area's `engines`)."""
    return sum(npu_logic(e[0], *e[2:]) for e in engines)


def chip_area(engines, bw, l2_mb) -> float:
    """mm2 of one chip: `engines` = list of (N, spad_kb, vec_mult, mac_formats, rescale_unit, dequantizer) (npu_area's
    arguments without bw), one DRAM PHY for `bw` GB/s shared by all engines, and l2_mb of L2 SRAM. The first engine
    is priced with npu_area(bw) and the others with bw = 0, so one engine and l2_mb = 0 gives npu_area exactly (same
    arithmetic, adding 0.0 changes nothing)."""
    total = npu_area(engines[0][0], engines[0][1], bw, *engines[0][2:])
    for e in engines[1:]:
        total += npu_area(e[0], e[1], 0, *e[2:])
    return total + l2_mb * EN["sram_mm2_per_mb"]


def l2_energy_j(l2_bytes) -> float:
    """Joules of `l2_bytes` bytes moved to or from the L2 (energy.json l2_pj_per_byte). The caller scales it by V(f)^2 like the
    other on-chip dynamic terms (system_energy_q)."""
    return l2_bytes * EN["l2_pj_per_byte"] * 1e-12


def _lane_ops(k):
    """(vector lane-ops, epilogue lane-ops) of a kernel; the epilogue (rescale at the array output) is counted apart."""
    vec = epi = 0
    for o in k.ops:
        e, t = KM.LANE_OPS.get(o.base, (0, 1) if o.base in KM.TRANSCENDENTAL else (1, 0))
        if o.epilogue:
            epi += (e + t) * o.numel
        else:
            vec += (e + t) * o.numel
    if k.kind == "attention":
        d = k.dims
        vec = 5 * d["B"] * d["H"] * d["L"] * d["S"]
    return vec, epi


def _macs(k):
    d = k.dims
    if k.kind in ("gemm", "bmm"):
        return d["M"] * d["N"] * d["K"] * d.get("batch", 1)
    if k.kind == "attention":
        return 2 * d["B"] * d["H"] * d["L"] * d["S"] * d["E"]
    return 0


def _x_format(k):
    if k.kind == "attention":
        return k.fmts[k.ops[0].ins[0][0]]
    return k.fmts[CM._gemm_roles(k.ops[0])[0]]


def _dequant_ops(k, hw):
    """3 ops per weight element per load: K x N x ceil(M / tile_m) for a GEMM with int8 / int4 weights and bf16 X."""
    if k.kind != "gemm":
        return 0
    d, o = k.dims, k.ops[0]
    x, w, _ = CM._gemm_roles(o)
    if not w.startswith("W") or k.fmts[w] not in ("int8", "int4") or k.fmts[x] != "bf16":
        return 0
    y = (k.ops[-1] if k.ops[-1].epilogue else o).outs[0][0]
    tile = CM._tile(d["M"], d["N"], d["K"], hw, True, (CM._fb(k, x), CM._fb(k, w), CM._fb(k, o.outs[0][0])),
                    CM._fb(k, y))
    return 3 * d["K"] * d["N"] * math.ceil(d["M"] / tile.m)


def system_energy_q(kernels_with_reps, scheme, N, f, hw, prm=None) -> float:
    """Joules of one run of [(Kernel, reps)] under `scheme` on Hardware `hw` at clock f (GHz).

    MAC pJ by the format of the kernel's X operand; vector lane-ops at the uniform format's pJ (bf16 otherwise);
    epilogue conversion ops at int_lane_op_pj; the dequantizer at dequant_op_pj; SRAM bytes 2 x DRAM bytes +
    2 x macs x X bytes / N; every dynamic term scaled by V(f)^2 / V(1)^2, DRAM not."""
    prm = prm or CM.load_params()
    v2 = (RT.volt(f) / RT.volt(1.0)) ** 2
    lane_fmt = scheme.uniform or "bf16"
    mac = lane = sram = dram = deq = epi_ops = 0.0
    for k, reps in kernels_with_reps:
        c = CM.kernel_cost(k, hw, prm)
        m = _macs(k)
        xf = _x_format(k) if m else lane_fmt
        vec, epi = _lane_ops(k)
        mac += reps * m * EN["mac_pj"][xf]
        lane += reps * vec * EN["lane_op_pj"][lane_fmt]
        epi_ops += reps * epi
        if k.kind == "attention" and k.fmts.get(k.ops[0].ins[0][0]) == "int8" and k.fmts[k.ops[0].outs[0][0]] != "int8":
            d = k.dims
            lane += reps * CM.ATTN_CONV_OPS * d["B"] * d["H"] * d["L"] * d["S"] * EN["lane_op_pj"][lane_fmt]
        if scheme.dequantizer:
            deq += reps * _dequant_ops(k, hw)
        sram += reps * (2 * c["bytes"] + 2 * m * FORMAT_BYTES[xf] / N)
        dram += reps * c["bytes"]
    dyn = (mac + lane + sram * EN["sram_pj_per_byte"] + epi_ops * EN["int_lane_op_pj"]
           + deq * EN["dequant_op_pj"]) * v2
    return (dyn + dram * EN["dram_pj_per_byte"]) * 1e-12
