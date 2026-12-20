"""Work item 4a — golden model: a pure-Python emulator of the generated tables.

It knows nothing about trees. It only executes tables.json the way the P4
pipeline in p4_switch/SEAM.md does:

    q_<feat> --tbl_<feat>--> code_<feat> --tbl_decision--> class_id --tbl_policy--> action

Ternary semantics: an entry matches iff ``(field & mask) == value`` for every key
field; among matching entries the largest priority wins. Two matching entries
with the same priority are a compiler bug and raise ``AmbiguityError``. A miss
runs the table's ``default_action``.
"""
from __future__ import annotations

import json

import numpy as np

from .tree_parse import FEATURE_ORDER


class AmbiguityError(RuntimeError):
    pass


class TableMiss(RuntimeError):
    pass


class Emulator:
    def __init__(self, tables):
        if not isinstance(tables, dict):
            with open(tables) as f:
                tables = json.load(f)
        self.doc = tables
        self.tables = {t["name"]: t for t in tables["tables"]}
        self.id_to_class = {v: k for k, v in tables["class_ids"].items()}
        # pre-sort ternary entries by descending priority
        self._sorted = {n: sorted(t["entries"], key=lambda e: -e["priority"])
                        for n, t in self.tables.items() if t["match_type"] == "ternary"}

    # ----------------------------------------------------------- scalar path
    def lookup(self, name: str, fields: dict):
        t = self.tables[name]
        if t["match_type"] == "exact":
            for e in t["entries"]:
                if all(fields[k] == m["value"] for k, m in e["match"].items()):
                    return e["action"], e["params"]
        else:
            hit = None
            for e in self._sorted[name]:
                if hit is not None and e["priority"] < hit["priority"]:
                    break
                if all(fields[k] & m["mask"] == m["value"] for k, m in e["match"].items()):
                    if hit is not None:
                        raise AmbiguityError(f"{name}: two entries match at priority {e['priority']}")
                    hit = e
            if hit is not None:
                return hit["action"], hit["params"]
        if t.get("default_action") is None:
            raise TableMiss(f"{name}: no entry matched {fields}")
        return t["default_action"]["action"], t["default_action"]["params"]

    def run(self, q: dict) -> dict:
        """q: quantized feature values (missing features -> 0, the yaml default)."""
        meta = {}
        for f in FEATURE_ORDER:
            _, p = self.lookup(f"tbl_{f}", {f"meta.q_{f}": int(q.get(f, 0))})
            meta[f"meta.code_{f}"] = p["code"]
        _, p = self.lookup("tbl_decision", meta)
        cid = p["class_id"]
        action, params = self.lookup("tbl_policy", {"meta.class_id": cid})
        return {"class": self.id_to_class[cid], "class_id": cid,
                "action": action, "params": params, "codes": meta}

    def classify(self, q: dict):
        return self.run(q)["class"]

    # ------------------------------------------------------- vectorised path
    def _ternary_np(self, name: str, cols: dict, n: int, param: str):
        """Vectorised ternary lookup. cols: field -> int64 array. Returns param array."""
        t = self.tables[name]
        out = np.full(n, -1, dtype=np.int64)
        done = np.zeros(n, dtype=bool)
        entries = self._sorted[name]
        i = 0
        while i < len(entries):                 # process one priority level at a time
            j = i
            while j < len(entries) and entries[j]["priority"] == entries[i]["priority"]:
                j += 1
            level_hit = np.zeros(n, dtype=bool)
            for e in entries[i:j]:
                sel = ~done
                for k, m in e["match"].items():
                    if m["mask"]:
                        sel &= (cols[k] & m["mask"]) == m["value"]
                    elif m["value"]:
                        sel &= False
                if np.any(sel & level_hit):
                    raise AmbiguityError(f"{name}: overlapping entries at priority {e['priority']}")
                level_hit |= sel
                out[sel] = e["params"][param]
            done |= level_hit
            i = j
        if not done.all():
            da = t.get("default_action")
            if da is None:
                raise TableMiss(f"{name}: {int((~done).sum())} inputs matched nothing")
            out[~done] = da["params"][param]
        return out

    def feature_codes_np(self, f: str, values) -> np.ndarray:
        v = np.asarray(values, dtype=np.int64)
        return self._ternary_np(f"tbl_{f}", {f"meta.q_{f}": v}, v.size, "code")

    def decision_np(self, codes: dict) -> np.ndarray:
        """codes: feature -> code array (missing features -> 0). Returns class ids."""
        n = len(next(iter(codes.values()))) if codes else 1
        cols = {f"meta.code_{f}": np.asarray(codes.get(f, np.zeros(n, np.int64)), np.int64)
                for f in FEATURE_ORDER}
        return self._ternary_np("tbl_decision", cols, n, "class_id")

    def classify_np(self, X: dict, n: int | None = None) -> np.ndarray:
        """X: feature -> array of quantized values. Returns array of class labels."""
        if n is None:
            n = len(next(iter(X.values())))
        codes = {f: self.feature_codes_np(f, X.get(f, np.zeros(n, np.int64))) for f in FEATURE_ORDER}
        cid = self.decision_np(codes)
        lut = np.empty(max(self.id_to_class) + 1, dtype=object)
        for k, v in self.id_to_class.items():
            lut[k] = v
        return lut[cid]
