# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""Hand spot-check of the packet -> flow labelling (Task 1 spec item 2).

What it does
  label.py gave every packet a flow_row (an index into the CIC CSV rows) and a label.
  Here we pick ~40 flows, stratified by label, and for each one compare
    - how many packets WE assigned to it from the pcap   (ours)
    - how many packets CIC says the flow has              (csv = Total Fwd + Total Backward)
  If the matching is right the two should be close. We also compare our observed
  time span (last packet - first packet) with the CSV Flow Duration.

Usage (from repo root; pass the CSVs in the SAME ORDER you gave label.py):
  python3 ml_training/src/spotcheck.py ml_training/output/wed_labelled.parquet \
      "shared/data/TrafficLabelling/Wednesday-workingHours.pcap_ISCX.csv" --attacker 10

  python3 ml_training/src/spotcheck.py ml_training/output/fri_labelled.parquet <csv1> <csv2> <csv3> --attacker 10

For the FIXED CSVs add:  --fixed --utc-offset-h N   (N = the value label_fixed.py printed)

Options: --n 40 (sample size), --seed 0, --tol 0.2 (relative tolerance),
         --attacker K (also check K benign flows involving 172.16.0.1),
         -o file.csv (full table is saved; default ml_training/output/spotcheck_<parquet name>.csv)

A flow is "ok" when |ours - csv| <= max(2, tol * csv).
"""
import argparse
import os

import numpy as np
import pandas as pd

UTC_OFFSET_H = 3                      # same constant as label.py (CSV local time = UTC-3)
ATTACKER = "172.16.0.1"
WANT = {"Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol",
        "Timestamp", "Flow Duration", "Label", "Total Fwd Packets",
        "Total Backward Packets"}


def load_csv_fixed(csvs, offset_h, attempted="attack"):
    """Same table, for the FIXED CSVs (see label_fixed.py). Row i == flow_row i."""
    from label_fixed import build_table, read_csv_fixed
    t = build_table(read_csv_fixed(csvs), attempted)
    start = t["local_start"].to_numpy() + offset_h * 3600.0
    src = t["src_ip"] + ":" + t["sport"].astype(str)
    dst = t["dst_ip"] + ":" + t["dport"].astype(str)
    return pd.DataFrame({
        "label": t["label"].to_numpy(), "src": src, "dst": dst,
        "key": t["proto"].astype(str) + "|" + np.where(src < dst, src + "|" + dst, dst + "|" + src),
        "csv_end": start + t["dur"].to_numpy(), "proto": t["proto"].to_numpy(),
        "csv_start": start, "csv_clock": t["clock"].to_numpy(),
        "csv_dur_s": t["dur"].to_numpy(), "csv_pkts": t["pkts"].to_numpy(),
        "atk": ((t["src_ip"] == ATTACKER) | (t["dst_ip"] == ATTACKER)).to_numpy()})


def load_csv(csvs):
    """Rebuild the CSV table EXACTLY as label.load_flows does, so row i == flow_row i."""
    parts = []
    for c in csvs:
        p = pd.read_csv(c, encoding="latin-1", usecols=lambda col: col.strip() in WANT)
        p.columns = p.columns.str.strip()
        parts.append(p)
    f = pd.concat(parts, ignore_index=True)
    f = f.dropna(subset=["Timestamp", "Label"]).reset_index(drop=True)
    dt = pd.to_datetime(f["Timestamp"], format="%d/%m/%Y %H:%M")
    dt = dt.where(dt.dt.hour >= 8, dt + pd.Timedelta(hours=12))        # hours 1-7 are PM
    start = (dt + pd.Timedelta(hours=UTC_OFFSET_H) - pd.Timestamp("1970-01-01")) \
        / pd.Timedelta(seconds=1)
    lab = f["Label"].str.strip()
    cls = np.where(lab == "BENIGN", "benign",
          np.where(lab.str.startswith("DoS"), "dos",
          np.where(lab.str.contains("Patator"), "bruteforce", lab.str.lower())))
    src = f["Source IP"].astype(str) + ":" + f["Source Port"].astype(int).astype(str)
    dst = f["Destination IP"].astype(str) + ":" + f["Destination Port"].astype(int).astype(str)
    dur = (f["Flow Duration"] / 1e6).clip(0, 600)
    out = pd.DataFrame({
        "label": cls,
        "src": src, "dst": dst,
        # same key for both directions of a connection (like label.py's lo/hi endpoints)
        "key": f["Protocol"].astype(int).astype(str) + "|" + np.where(src < dst, src + "|" + dst, dst + "|" + src),
        "csv_end": start.to_numpy() + 60 + dur.to_numpy(),
        "proto": f["Protocol"].astype(int),
        "csv_start": start.to_numpy(),
        "csv_clock": dt.dt.strftime("%H:%M").to_numpy(),
        "csv_dur_s": (f["Flow Duration"] / 1e6).clip(0, 600).to_numpy(),
        "csv_pkts": (f["Total Fwd Packets"] + f["Total Backward Packets"]).astype(int).to_numpy(),
        "atk": ((f["Source IP"] == ATTACKER) | (f["Destination IP"] == ATTACKER)).to_numpy(),
    })
    return out


def read_packets(path):
    """Yield DataFrames with columns flow_row, ts, label (in chunks: Friday has 10M rows)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=2_000_000, columns=["flow_row", "ts", "label"]):
        yield batch.to_pandas()


def per_flow(chunks):
    """Packets per flow_row: count, first time, last time, label seen in the parquet."""
    parts = []
    for df in chunks:
        df = df[df["flow_row"] >= 0]
        parts.append(df.groupby("flow_row").agg(ours=("ts", "size"), t0=("ts", "min"),
                                                t1=("ts", "max"), plabel=("label", "first")))
    allp = pd.concat(parts)
    return allp.groupby(level=0).agg(ours=("ours", "sum"), t0=("t0", "min"),
                                     t1=("t1", "max"), plabel=("plabel", "first"))


def mixed_overlap(t):
    """Whole-CSV check: rows whose time window overlaps a row with the SAME addresses but a
    DIFFERENT label (next row in time, same key). These are the packets that can get the
    wrong label. Returns a per-row boolean and prints a summary."""
    o = t.sort_values(["key", "csv_start"])
    nxt_same = o["key"].eq(o["key"].shift(-1))
    nxt_overlap = nxt_same & (o["csv_start"].shift(-1) <= o["csv_end"])
    nxt_diff = o["label"].ne(o["label"].shift(-1))
    pair = nxt_overlap & nxt_diff
    flag = pair | pair.shift(1, fill_value=False)           # mark both rows of the pair
    flag = flag.reindex(t.index)
    pairs = (o["label"] + " / " + o["label"].shift(-1))[pair]
    pairs = pairs.map(lambda x: " / ".join(sorted(x.split(" / "))))
    print(f"\nWHOLE-CSV CHECK: {int(flag.sum()):,} of {len(t):,} CSV rows ({flag.mean():.2%}) overlap "
          f"a same-address row with a DIFFERENT label; packets we assigned to them: "
          f"{int(t.loc[flag, 'ours'].sum()):,} of {int(t['ours'].sum()):,}")
    print("label pairs involved (count of overlapping pairs):")
    print(pairs.value_counts().head(10).to_string())
    return flag


def siblings(t, flow_rows, window=120):
    """For each flow_row: other CSV rows with the same addresses within +-window seconds."""
    for r in flow_rows:
        x = t.loc[r]
        sib = t[(t["key"] == x["key"]) & (t.index != r) &
                (t["csv_start"] <= x["csv_end"] + window) & (t["csv_end"] >= x["csv_start"] - window)]
        print(f"\nrow {r} [{x['label']}] {x['src']} -> {x['dst']}  {x['csv_clock']}  "
              f"csv={x['csv_pkts']} ours={x['ours']}  siblings: {len(sib)}")
        if len(sib):
            sib = sib.assign(dt=sib["csv_start"] - x["csv_start"]).sort_values("dt").head(8)
            print(sib[["label", "csv_clock", "dt", "csv_pkts", "csv_dur_s", "ours"]]
                  .rename(columns={"dt": "start_minus_this_s"})
                  .to_string(float_format=lambda v: f"{v:.2f}"))


def sample(t, n, seed, attacker):
    """Stratified pick of flow_rows: ~n/len(classes) per label (+ optional attacker-IP benign)."""
    rng = np.random.default_rng(seed)
    classes = sorted(c for c in t["label"].unique() if c != "ambiguous")
    per = int(np.ceil(n / len(classes)))
    rows = []
    for c in classes:
        mask = (t["label"] == c) & ~t["atk"] if c == "benign" else (t["label"] == c)
        idx = t.index[mask].to_numpy()
        if len(idx):
            for r in rng.choice(idx, size=min(per, len(idx)), replace=False):
                rows.append((int(r), c))
    if attacker:
        idx = t.index[(t["label"] == "benign") & t["atk"]].to_numpy()
        if len(idx):
            for r in rng.choice(idx, size=min(attacker, len(idx)), replace=False):
                rows.append((int(r), "benign@172.16.0.1"))
    return pd.DataFrame(rows, columns=["flow_row", "stratum"]).set_index("flow_row")


def run(parquet, csvs, n=40, seed=0, tol=0.2, attacker=0, chunks=None,
        fixed=False, offset_h=None, attempted="attack"):
    csv = load_csv_fixed(csvs, offset_h, attempted) if fixed else load_csv(csvs)
    pk = per_flow(chunks if chunks is not None else read_packets(parquet))
    if len(pk) and pk.index.max() >= len(csv):
        raise SystemExit("flow_row points past the end of the CSV table: wrong CSVs or wrong "
                         "order (must match the label.py command).")
    t = csv.join(pk, how="left")
    t["ours"] = t["ours"].fillna(0).astype(int)
    t["ratio"] = t["ours"] / t["csv_pkts"].clip(lower=1)
    t["our_span_s"] = t["t1"] - t["t0"]
    t["t0_off_s"] = t["t0"] - t["csv_start"]
    t["ok"] = (t["ours"] - t["csv_pkts"]).abs() <= np.maximum(2, tol * t["csv_pkts"])
    return t, sample(t, n, seed, attacker)


def report(t, s, tol, out, sib_all=False):
    d = s.join(t)
    d.index.name = "flow_row"
    show = d.reset_index()[["flow_row", "stratum", "src", "dst", "proto", "csv_clock",
                            "csv_pkts", "ours", "ratio", "csv_dur_s", "our_span_s",
                            "t0_off_s", "ok"]]
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 30)
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nok = |ours - csv| <= max(2, {tol:.0%} of csv)\n")
    g = d.groupby("stratum").agg(flows=("ok", "size"), ok=("ok", "sum"),
                                 zero_pkts=("ours", lambda x: int((x == 0).sum())),
                                 median_ratio=("ratio", "median"))
    g["share_ok"] = g["ok"] / g["flows"]
    print(g.to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"\nOVERALL: {int(d['ok'].sum())}/{len(d)} flows within tolerance "
          f"({d['ok'].mean():.0%}); {int((d['ours'] == 0).sum())} got no packets at all")
    bad = show[~show["ok"]]
    if len(bad):
        print("\nflows that FAIL (look at these by hand):")
        print(bad.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if sib_all or len(bad):
        print("\n=== SIBLING ROWS (same addresses, +-2 min) ===")
        siblings(t, list(d.index) if sib_all else list(bad["flow_row"]))
    mixed_overlap(t)
    show.to_csv(out, index=False)
    print(f"\nfull table saved to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packets", help="labelled parquet from label.py")
    ap.add_argument("csvs", nargs="+", help="same CSVs, same order as the label.py command")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.2)
    ap.add_argument("--attacker", type=int, default=0,
                    help="also check this many benign flows that involve 172.16.0.1")
    ap.add_argument("--fixed", action="store_true",
                    help="CSVs are the FIXED release (new columns/timestamps); needs --utc-offset-h")
    ap.add_argument("--utc-offset-h", type=int, default=None,
                    help="the value label_fixed.py printed")
    ap.add_argument("--attempted", choices=["attack", "drop"], default="attack")
    ap.add_argument("--sib-all", action="store_true", help="show siblings for every sampled flow")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.packets) or ".",
                                "spotcheck_" + os.path.basename(a.packets).replace(".parquet", ".csv"))
    if a.fixed and a.utc_offset_h is None:
        raise SystemExit("--fixed needs --utc-offset-h N (the value label_fixed.py printed)")
    t, s = run(a.packets, a.csvs, a.n, a.seed, a.tol, a.attacker,
               fixed=a.fixed, offset_h=a.utc_offset_h, attempted=a.attempted)
    report(t, s, a.tol, out, a.sib_all)


if __name__ == "__main__":
    main()