# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""Label packets with CIC-IDS2017 flow labels.

Usage:
  python3 ml_training/src/label.py ml_training/output/wed_full.parquet \
      "shared/data/TrafficLabelling/Wednesday-workingHours.pcap_ISCX" -o ml_training/output/wed_labelled.parquet
  Several CSVs for one pcap are fine (Friday): pass them all after the packets file.
  add --max-batches 2 for a quick test (2M packets)

Packet -> flow match: same protocol and endpoints (either direction), packet time
inside [flow start, flow start + 60 s + duration]. CSV times are minute-resolution,
12-hour clock without AM/PM, local time (UTC-3).
"""
import argparse
import ipaddress
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

UTC_OFFSET_H = 3      # CSV local time = UTC-3 (verified against the pcap)
MAX_DUR_S = 600       # clip bad Flow Duration values (CIC has negatives/outliers)
SLACK_S = 1.0
NEEDED = {"Source IP", "Source Port", "Destination IP", "Destination Port",
          "Protocol", "Timestamp", "Flow Duration", "Label"}


def ip_int(series):
    m = {}
    for v in series.unique():
        try:
            m[v] = int(ipaddress.IPv4Address(v))
        except ValueError:
            m[v] = -1                      # IPv6 / garbage: never matches
    return series.map(m).astype("int64").to_numpy()


def endpoints(sip, sport, dip, dport):
    a = (sip << 16) | sport
    b = (dip << 16) | dport
    return np.minimum(a, b), np.maximum(a, b)   # same key for both directions


def load_flows(csvs):
    parts = []
    for c in csvs:                      # strip headers per file, then stack (Friday has 3 CSVs)
        p = pd.read_csv(c, encoding="latin-1", usecols=lambda col: col.strip() in NEEDED)
        p.columns = p.columns.str.strip()
        parts.append(p)
    f = pd.concat(parts, ignore_index=True)
    f = f.dropna(subset=["Timestamp", "Label"]).reset_index(drop=True)
    dt = pd.to_datetime(f["Timestamp"], format="%d/%m/%Y %H:%M")
    dt = dt.where(dt.dt.hour >= 8, dt + pd.Timedelta(hours=12))   # hours 1-7 are PM
    start = (dt + pd.Timedelta(hours=UTC_OFFSET_H) - pd.Timestamp("1970-01-01")) \
        / pd.Timedelta(seconds=1)
    dur = (f["Flow Duration"] / 1e6).clip(0, MAX_DUR_S)
    lab = f["Label"].str.strip()
    cls = np.where(lab == "BENIGN", "benign",
          np.where(lab.str.startswith("DoS"), "dos",
          np.where(lab.str.contains("Patator"), "bruteforce", lab.str.lower())))
    lo, hi = endpoints(ip_int(f["Source IP"]), f["Source Port"].to_numpy(np.int64),
                       ip_int(f["Destination IP"]), f["Destination Port"].to_numpy(np.int64))
    flows = pd.DataFrame({
        "start": start.to_numpy() - SLACK_S,
        "end": start.to_numpy() + 60 + dur.to_numpy() + SLACK_S,
        "proto": f["Protocol"].to_numpy(np.int64), "lo": lo, "hi": hi,
        "label": cls, "flow_row": np.arange(len(f), dtype=np.int64)})
    flows = flows[(flows.lo >= 0)].sort_values("start").reset_index(drop=True)
    flows["conflict"] = flows.groupby(["proto", "lo", "hi", "start"])["label"].transform("nunique") > 1
    print(f"flows: {len(flows):,}; flows in conflicting-label groups: {flows['conflict'].sum():,}")
    return flows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packets"); ap.add_argument("csvs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--max-batches", type=int, default=None)
    args = ap.parse_args()

    flows = load_flows(args.csvs)
    pf = pq.ParquetFile(args.packets)
    writer, counts, unmatched_proto, attacker = None, Counter(), Counter(), Counter()

    for i, batch in enumerate(pf.iter_batches(batch_size=1_000_000)):
        if args.max_batches and i >= args.max_batches:
            break
        p = batch.to_pandas()
        lo, hi = endpoints(ip_int(p["src_ip"]), p["sport"].to_numpy(np.int64),
                           ip_int(p["dst_ip"]), p["dport"].to_numpy(np.int64))
        k = pd.DataFrame({"ts": p["ts"].to_numpy(), "proto": p["proto"].to_numpy(np.int64),
                          "lo": lo, "hi": hi, "pos": np.arange(len(p))}).sort_values("ts")
        m = pd.merge_asof(k, flows, left_on="ts", right_on="start",
                          by=["proto", "lo", "hi"], direction="backward")
        bad = ~(m["ts"] <= m["end"])                      # no flow, or packet after flow end
        m["label"] = m["label"].where(~bad, "unmatched")
        m["flow_row"] = m["flow_row"].where(~bad, -1).fillna(-1).astype("int64")
        amb = m["conflict"].fillna(False).astype(bool) & ~bad
        m["label"] = m["label"].where(~amb, "ambiguous")
        m = m.sort_values("pos")
        p["label"] = m["label"].to_numpy()
        p["flow_row"] = m["flow_row"].to_numpy()
        counts.update(p["label"].value_counts().to_dict())
        atk = (p["src_ip"] == "172.16.0.1") | (p["dst_ip"] == "172.16.0.1")
        p["atk_ip"] = atk.to_numpy()          # lets data.py --clean drop "benign" packets of the attacker address
        attacker.update(p.loc[atk, "label"].value_counts().to_dict())
        unmatched_proto.update(p.loc[p["label"] == "unmatched", "proto"].value_counts().to_dict())
        table = pa.Table.from_pandas(p, preserve_index=False)
        writer = writer or pq.ParquetWriter(args.out, table.schema)
        writer.write_table(table)
        print(f"  batch {i + 1}: {sum(counts.values()):,} packets", flush=True)
    writer.close()
    total = sum(counts.values())
    print("\nlabel counts:")
    for lab, n in counts.most_common():
        print(f"  {lab:12s} {n:>12,}  {n / total:6.2%}")
    print("unmatched by protocol:", dict(unmatched_proto))
    print("packets to/from 172.16.0.1 by label:", dict(attacker))


if __name__ == "__main__":
    main()