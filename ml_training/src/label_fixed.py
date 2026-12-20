# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""Label packets with the FIXED CIC-IDS2017 CSVs (WTMC 2021: repaired CICFlowMeter, regenerated flows).

Usage (from the repo root):
  python3 ml_training/src/label_fixed.py ml_training/output/wed_full.parquet "<fixed Wednesday csv>" \
      -o ml_training/output/wedfix_labelled.parquet
  options: --utc-offset-h N   (default: estimated from the data and printed; reuse the printed value)
           --attempted attack|drop   what to do with "X - Attempted" flows (default attack)
           --max-batches 2           quick test (2M packets)

The output has the same columns as label.py (label, flow_row, atk_ip), so tree.py, oracle.py and
spotcheck.py work on it unchanged. Name it with a NEW prefix (wedfix_, frifix_) so nothing is overwritten.

What is different from label.py (and why):
  * one CSV per day; columns are called Src IP / Dst IP / Total Fwd Packet / Total Bwd packets
  * Timestamp has SECONDS and an explicit AM/PM:  dd/mm/YYYY hh:mm:ss AM  -> no 12-hour guessing,
    and the +60 s minute-resolution slack is gone: window = [start - 1 s, start + duration + 2 s]
  * the time zone of the CSV clock is not assumed: it is estimated from the first 1M packets
  * labels like "DoS Hulk - Attempted" (flow with no payload): --attempted attack maps them to the
    base class (dos); --attempted drop gives them the label "attempted" which data.py excludes
  * ambiguity rule is wider: two rows with the SAME addresses whose time windows overlap and whose
    labels differ both become `ambiguous` (label.py only caught rows starting in the same minute)
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label import endpoints, ip_int          # same helpers as label.py

SLACK_S = 1.0
MAX_DUR_S = 600
TS_FORMAT = "%d/%m/%Y %I:%M:%S %p"
RENAME = {"Src IP": "Source IP", "Dst IP": "Destination IP", "Src Port": "Source Port",
          "Dst Port": "Destination Port", "Total Fwd Packet": "Total Fwd Packets",
          "Total Bwd packets": "Total Backward Packets"}
NEEDED = {"Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp", "Flow Duration",
          "Label", "Total Fwd Packet", "Total Bwd packets",
          "Source IP", "Source Port", "Destination IP", "Destination Port",
          "Total Fwd Packets", "Total Backward Packets"}


def read_csv_fixed(csvs):
    """Read + stack the fixed CSVs. Row i of the result is flow_row i (spotcheck relies on this)."""
    parts = []
    for c in csvs:
        p = pd.read_csv(c, encoding="latin-1", usecols=lambda col: col.strip() in NEEDED)
        p.columns = [RENAME.get(x.strip(), x.strip()) for x in p.columns]
        parts.append(p)
    f = pd.concat(parts, ignore_index=True)
    f["dt"] = pd.to_datetime(f["Timestamp"], format=TS_FORMAT, errors="coerce")
    n0 = len(f)
    f = f.dropna(subset=["dt", "Label"]).reset_index(drop=True)
    if len(f) < n0:
        print(f"dropped {n0 - len(f):,} CSV rows with a bad timestamp or no label")
    return f


def map_labels(label, attempted="attack"):
    lab = label.astype(str).str.strip()
    att = lab.str.contains(r"(?i)attempted")
    base = lab.str.replace(r"(?i)\s*-\s*attempted\s*$", "", regex=True)
    cls = np.where(base == "BENIGN", "benign",
          np.where(base.str.startswith("DoS"), "dos",
          np.where(base.str.contains("Patator"), "bruteforce", base.str.lower())))
    if attempted == "drop":
        cls = np.where(att, "attempted", cls)
    return cls, att.to_numpy()


def build_table(f, attempted="attack"):
    cls, att = map_labels(f["Label"], attempted)
    t = pd.DataFrame({
        "label": cls, "attempted": att,
        "src_ip": f["Source IP"].astype(str), "dst_ip": f["Destination IP"].astype(str),
        "sport": f["Source Port"].astype(np.int64), "dport": f["Destination Port"].astype(np.int64),
        "proto": f["Protocol"].astype(np.int64),
        "local_start": ((f["dt"] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(),
        "clock": f["dt"].dt.strftime("%H:%M:%S").to_numpy(),
        "dur": (f["Flow Duration"] / 1e6).clip(0, MAX_DUR_S).to_numpy(),
    })
    if "Total Fwd Packets" in f and "Total Backward Packets" in f:
        t["pkts"] = (f["Total Fwd Packets"] + f["Total Backward Packets"]).astype(int).to_numpy()
    return t


def estimate_offset_h(p, tbl):
    """Hours to ADD to the CSV clock to get the pcap's epoch time. Uses the first packet of every
    address pair in this batch against the earliest CSV flow of the same pair; the median is robust."""
    lo, hi = endpoints(ip_int(p["src_ip"]), p["sport"].to_numpy(np.int64),
                       ip_int(p["dst_ip"]), p["dport"].to_numpy(np.int64))
    pk = pd.DataFrame({"proto": p["proto"].to_numpy(np.int64), "lo": lo, "hi": hi,
                       "ts": p["ts"].to_numpy()}).groupby(["proto", "lo", "hi"])["ts"].min()
    flo, fhi = endpoints(ip_int(tbl["src_ip"]), tbl["sport"].to_numpy(np.int64),
                         ip_int(tbl["dst_ip"]), tbl["dport"].to_numpy(np.int64))
    fl = pd.DataFrame({"proto": tbl["proto"].to_numpy(), "lo": flo, "hi": fhi,
                       "t": tbl["local_start"].to_numpy()}).groupby(["proto", "lo", "hi"])["t"].min()
    j = pd.concat([pk, fl], axis=1, join="inner")
    if len(j) < 50:
        raise SystemExit("could not estimate the time-zone offset (too few shared address pairs); "
                         "pass --utc-offset-h N yourself")
    delta = j["ts"] - j["t"]
    off = int(round(delta.median() / 3600))
    resid = (delta - off * 3600).median()
    share = float(((delta - off * 3600).abs() < 120).mean())
    print(f"time-zone offset estimate: CSV clock + {off} h = pcap time "
          f"(median residual {resid:.1f} s; {share:.0%} of {len(j):,} address pairs within 2 min)")
    if share < 0.5:
        print("WARNING: weak agreement, check the offset by hand and pass --utc-offset-h")
    return off


def make_flows(tbl, offset_h):
    lo, hi = endpoints(ip_int(tbl["src_ip"]), tbl["sport"].to_numpy(np.int64),
                       ip_int(tbl["dst_ip"]), tbl["dport"].to_numpy(np.int64))
    s0 = tbl["local_start"].to_numpy() + offset_h * 3600.0
    flows = pd.DataFrame({"start": s0 - SLACK_S, "end": s0 + tbl["dur"].to_numpy() + 1.0 + SLACK_S,
                          "proto": tbl["proto"].to_numpy(), "lo": lo, "hi": hi,
                          "label": tbl["label"].to_numpy(),
                          "flow_row": np.arange(len(tbl), dtype=np.int64)})
    flows = flows[flows.lo >= 0].sort_values(["proto", "lo", "hi", "start"]).reset_index(drop=True)
    key = flows[["proto", "lo", "hi"]]
    same_next = key.eq(key.shift(-1)).all(axis=1)
    pair = same_next & (flows["start"].shift(-1) <= flows["end"]) \
        & (flows["label"] != flows["label"].shift(-1))
    flows["conflict"] = pair | pair.shift(1, fill_value=False)
    flows = flows.sort_values("start").reset_index(drop=True)
    print(f"flows: {len(flows):,}; flows overlapping a same-address flow with a different label: "
          f"{int(flows['conflict'].sum()):,}")
    return flows


def label_batch(p, flows):
    """Same matching as label.py: latest flow of the same address pair that started before the packet."""
    lo, hi = endpoints(ip_int(p["src_ip"]), p["sport"].to_numpy(np.int64),
                       ip_int(p["dst_ip"]), p["dport"].to_numpy(np.int64))
    k = pd.DataFrame({"ts": p["ts"].to_numpy(), "proto": p["proto"].to_numpy(np.int64),
                      "lo": lo, "hi": hi, "pos": np.arange(len(p))}).sort_values("ts")
    m = pd.merge_asof(k, flows, left_on="ts", right_on="start", by=["proto", "lo", "hi"],
                      direction="backward")
    bad = ~(m["ts"] <= m["end"])
    m["label"] = m["label"].where(~bad, "unmatched")
    m["flow_row"] = m["flow_row"].where(~bad, -1).fillna(-1).astype("int64")
    amb = m["conflict"].fillna(False).astype(bool) & ~bad
    m["label"] = m["label"].where(~amb, "ambiguous")
    m = m.sort_values("pos")
    p = p.copy()
    p["label"] = m["label"].to_numpy()
    p["flow_row"] = m["flow_row"].to_numpy()
    p["atk_ip"] = ((p["src_ip"] == "172.16.0.1") | (p["dst_ip"] == "172.16.0.1")).to_numpy()
    return p


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("packets"); ap.add_argument("csvs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--utc-offset-h", type=int, default=None)
    ap.add_argument("--attempted", choices=["attack", "drop"], default="attack")
    ap.add_argument("--max-batches", type=int, default=None)
    args = ap.parse_args()

    tbl = build_table(read_csv_fixed(args.csvs), args.attempted)
    print("CSV classes (flows):", dict(tbl["label"].value_counts()),
          "| 'Attempted' flows:", int(tbl["attempted"].sum()), f"(--attempted {args.attempted})")

    pf = pq.ParquetFile(args.packets)
    writer, counts, attacker, flows = None, Counter(), Counter(), None
    for i, batch in enumerate(pf.iter_batches(batch_size=1_000_000)):
        if args.max_batches and i >= args.max_batches:
            break
        p = batch.to_pandas()
        if flows is None:
            off = args.utc_offset_h if args.utc_offset_h is not None else estimate_offset_h(p, tbl)
            print(f"using --utc-offset-h {off}  (reuse this value for spotcheck.py)")
            flows = make_flows(tbl, off)
        p = label_batch(p, flows)
        counts.update(p["label"].value_counts().to_dict())
        attacker.update(p.loc[p["atk_ip"], "label"].value_counts().to_dict())
        table = pa.Table.from_pandas(p, preserve_index=False)
        writer = writer or pq.ParquetWriter(args.out, table.schema)
        writer.write_table(table)
        print(f"  batch {i + 1}: {sum(counts.values()):,} packets", flush=True)
    writer.close()
    total = sum(counts.values())
    print("\nlabel counts:")
    for lab, n in counts.most_common():
        print(f"  {lab:12s} {n:>12,}  {n / total:6.2%}")
    print("packets to/from 172.16.0.1 by label:", dict(attacker))


if __name__ == "__main__":
    main()