# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""data.py -- load one or more labelled day files as ONE training table.

Used by tree.py and oracle.py so both see exactly the same rows and the same flow ids.

Each day file (made by label.py) has a `label` column (benign, dos, ddos, portscan, bot,
heartbleed, ambiguous, unmatched) and a `flow_row` column (id of the matched CSV flow).

What this does:
  * keeps benign + the attack types, drops ambiguous / unmatched / heartbleed
  * y = 0 for benign, 1 for any attack (the model is binary: attack or not)
  * keeps the real attack type in the `label` column, for per-attack-type reporting
  * makes flow ids unique across days (flow_row of day 2 is shifted past day 1), so the
    flow-level split never mixes two different flows that happen to share an id

With a single Wednesday file the result is identical to what tree.py did before.
"""
import numpy as np
import pandas as pd

FEATS = ["pkt_len", "proto", "sport", "dport", "tcp_flags", "ttl", "tcp_win"]
KEEP = ("benign", "dos", "ddos", "portscan", "bot", "bruteforce")      # everything else is excluded


def _read(path, columns):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=columns, read_dictionary=["label"]).to_pandas()


def load_labelled(paths, reader=None, frac=1.0, seed=0, clean=False):
    """paths: one parquet path or a list. Returns (table, y); table has FEATS, label, flow_row.

    frac < 1 keeps that random share of FLOWS (all packets of a kept flow), the same share for
    every class and day, so class proportions stay realistic and the flow-level split is still
    valid. Use it for fast runs and the demo (e.g. frac=0.1). The random numbers here use a
    different stream from the train/test split on purpose.

    clean=True drops packets labelled benign that involve the attacker address 172.16.0.1
    (needs the `atk_ip` column that label.py writes). Those packets sit inside the attack
    time windows (CIC probably labelled the tail ACKs of attack connections as benign), so they
    are suspect labels. Report results with and without it."""
    if isinstance(paths, (str, bytes)) or not hasattr(paths, "__iter__"):
        paths = [paths]
    reader = reader or _read
    parts, offset = [], 0
    for day, path in enumerate(paths):
        t = reader(path, FEATS + ["label", "flow_row"] + (["atk_ip"] if clean else []))
        t = t[t["label"].isin(KEEP)]
        if clean:
            t = t[~((t["label"] == "benign") & t["atk_ip"])].drop(columns="atk_ip")
        if frac < 1.0:
            keep = np.random.default_rng(seed + 1000 + day).random(int(t["flow_row"].max()) + 1) < frac
            t = t[keep[t["flow_row"].to_numpy()]]
        t = t.reset_index(drop=True)
        t["flow_row"] = t["flow_row"].to_numpy(np.int64) + offset
        offset = int(t["flow_row"].max()) + 1          # next day starts after this day's last flow
        parts.append(t)
    t = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    t["label"] = t["label"].astype(str).astype("category")
    y = (t["label"].to_numpy() != "benign").astype(np.int8)
    return t, y


_DAY = {"mon": "monday", "tue": "tuesday", "wed": "wednesday", "thu": "thursday", "fri": "friday"}


def dataset_name(paths):
    """'cic-ids2017-wednesday' for wed_labelled.parquet; 'cic-ids2017-wednesday-friday' for two days."""
    from pathlib import Path
    paths = [paths] if isinstance(paths, str) else list(paths)
    days = [_DAY.get(Path(p).stem.split("_")[0], Path(p).stem.split("_")[0]) for p in paths]
    return "cic-ids2017-" + "-".join(days)