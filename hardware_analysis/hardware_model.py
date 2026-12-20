"""Analytical TCAM vs. direct-indexed SRAM hardware cost model."""
from __future__ import annotations

TCAM_CELL_T = 16       # 16T ternary cell
PE_PER_ENTRY_T = 6     # priority encoder overhead per TCAM entry
SRAM_CELL_T = 6        # 6T SRAM cell
DEC_PER_ROW_T = 4      # address decoder overhead per LUT row
CODE_BITS = 8          # feature range code width from p4_switch/SEAM.md


def tcam_area(width: int, entries: int) -> int:
    if entries <= 0:
        return 0
    return entries * (TCAM_CELL_T * width + PE_PER_ENTRY_T)


def direct_area(width: int, code_bits: int = CODE_BITS) -> int:
    return (1 << width) * (SRAM_CELL_T * code_bits + DEC_PER_ROW_T)


def tcam_search_energy(width: int, entries: int) -> int:
    return 0 if entries <= 0 else entries * width


def direct_lookup_energy(code_bits: int = CODE_BITS) -> int:
    return code_bits


def crossover_width(entries: int, code_bits: int = CODE_BITS) -> dict:
    """Bit-width below which a direct 2^w SRAM lookup beats an N-entry TCAM."""
    if entries <= 0:
        return {"entries": entries, "max_direct_bits": 0, "exact_crossover": None}

    max_direct = max(
        (w for w in range(1, 17) if direct_area(w, code_bits) <= tcam_area(w, entries)),
        default=0,
    )
    row_t = SRAM_CELL_T * code_bits + DEC_PER_ROW_T

    def diff(w: float) -> float:
        return (2.0 ** w) * row_t - entries * (TCAM_CELL_T * w + PE_PER_ENTRY_T)

    exact = None
    if diff(1.0) <= 0 < diff(16.0):
        lo, hi = 1.0, 16.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if diff(mid) <= 0:
                lo = mid
            else:
                hi = mid
        exact = round(0.5 * (lo + hi), 2)

    return {"entries": entries, "max_direct_bits": max_direct, "exact_crossover": exact}


def hybrid_table_cost(report: dict, code_bits: int = CODE_BITS) -> dict:
    """Compare pure-TCAM vs. picking direct SRAM per feature table when smaller."""
    tcam_total = 0
    hybrid_total = 0
    choices = {}

    for name, info in report["per_table"].items():
        if info["match_type"] != "ternary":
            continue
        n, kw = info["entries"], info["key_width"]
        if n == 0:
            choices[name] = "unused"
            continue
        tc = tcam_area(kw, n)
        tcam_total += tc
        if name == "tbl_decision":
            hybrid_total += tc
            choices[name] = "tcam"
        else:
            dc = direct_area(kw, code_bits)
            if dc < tc:
                hybrid_total += dc
                choices[name] = "direct"
            else:
                hybrid_total += tc
                choices[name] = "tcam"

    saving = round(100.0 * (1.0 - hybrid_total / tcam_total), 2) if tcam_total else 0.0
    return {
        "tcam_area": tcam_total,
        "hybrid_area": hybrid_total,
        "saving_pct": saving,
        "tables": choices,
    }


def crossover_sweep(
    entry_counts=(8, 16, 40, 64, 128, 256, 577),
    widths=(2, 4, 6, 8, 10, 12, 16),
    code_bits: int = CODE_BITS,
) -> list[dict]:
    rows = []
    for n in entry_counts:
        for w in widths:
            tc = tcam_area(w, n)
            dc = direct_area(w, code_bits)
            best = min(tc, dc)
            rows.append({
                "entries": n,
                "width": w,
                "tcam_area": tc,
                "direct_area": dc,
                "cheaper": "direct" if dc <= tc else "tcam",
                "saving_pct": round(100.0 * (1.0 - best / tc), 1) if tc else 0.0,
                "tcam_energy": tcam_search_energy(w, n),
                "direct_energy": direct_lookup_energy(code_bits),
            })
    return rows
