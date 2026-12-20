"""Validate Task 3 tables offline and encode writes against the compiled P4Info."""
from __future__ import annotations

from tcam_compiler.src.tree_parse import FEATURE_ORDER, feature_bits, load_features
from tcam_compiler.src.verify import check_static


def _uint(value, bits, field):
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ValueError(f"{field}: {value!r} does not fit bit<{bits}>")


def _check_match(name, match, widths, ternary, priority):
    _uint(priority, 31, f"{name} priority")
    if (priority > 0) != ternary:
        raise ValueError(f"{name}: priority must be {'positive' if ternary else 'zero'}")
    if match.keys() != widths.keys():
        raise ValueError(f"{name}: expected match fields {list(widths)}")
    for field, width in widths.items():
        pair = match[field]
        if pair.keys() != ({"value", "mask"} if ternary else {"value"}):
            raise ValueError(f"{name}: invalid match for {field}")
        for key, value in pair.items():
            _uint(value, width, f"{field} {key}")
        if ternary and pair["value"] & ~pair["mask"]:
            raise ValueError(f"{field}: value has bits outside mask")


def _check_params(action, params, widths):
    if params.keys() != widths.keys():
        raise ValueError(f"{action}: expected parameters {list(widths)}")
    for field, width in widths.items():
        _uint(params[field], width, f"{action} {field}")


def validate(tables: dict) -> None:
    """Check the entire classifier before installing any entries."""
    try:
        _validate(tables)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Malformed tables.json: {exc}") from exc


def _validate(tables):
    features = load_features()
    if features["version"] != 2 or features["quant_method"] != "truncate":
        raise ValueError("Expected features.yaml v2 with truncation")
    if tables["version"] != 1 or tables["code_width"] != 8:
        raise ValueError("Expected tables.json v1 with 8-bit codes")
    bits = tables["bit_config"]
    if bits.keys() != set(FEATURE_ORDER) or any(type(b) is not int for b in bits.values()):
        raise ValueError("bit_config must give an integer width for all seven features")
    feature_bits(tables, features)  # Includes native width limits and sweep:false.

    ids, marks = tables["class_ids"], tables["dscp"]
    if tables["mode"] not in ("verify", "mitigate") or not ids or ids.keys() != marks.keys():
        raise ValueError("Invalid mode, classes or DSCP map")
    for label, cid in ids.items():
        _uint(cid, 8, "class_id")
        _uint(marks[label], 6, "dscp")
    if len(set(ids.values())) != len(ids) or len(set(marks.values())) != len(ids):
        raise ValueError("Class IDs and DSCP marks must each be unique")

    # (key widths, allowed actions and parameter widths, expected default)
    schema = {
        f"tbl_{f}": ({f"meta.q_{f}": bits[f]}, {f"set_code_{f}": {"code": 8}},
                     {"action": f"set_code_{f}", "params": {"code": 0}})
        for f in FEATURE_ORDER
    }
    schema["tbl_decision"] = ({f"meta.code_{f}": 8 for f in FEATURE_ORDER},
                              {"set_class": {"class_id": 8}}, None)
    schema["tbl_policy"] = ({"meta.class_id": 8},
                            {"act_mark": {"dscp": 6}, "act_forward": {}, "act_drop": {}},
                            {"action": "act_forward", "params": {}})
    by_name = {t["name"]: t for t in tables["tables"]}
    if len(tables["tables"]) != len(schema) or by_name.keys() != schema.keys():
        raise ValueError("Expected seven feature tables, tbl_decision and tbl_policy exactly once")
    for name, (widths, actions, default) in schema.items():
        table = by_name[name]
        kind = "exact" if name == "tbl_policy" else "ternary"
        keys = [{"field": k, "width": w} for k, w in widths.items()]
        if table["key"] != keys or table["match_type"] != kind:
            raise ValueError(f"{name}: expected {kind} keys {keys}")
        if table["default_action"] != default:
            raise ValueError(f"{name}: invalid default action")
        for row in table["entries"]:
            _check_match(name, row["match"], widths, kind == "ternary", row["priority"])
            action = row["action"]
            if action not in actions:
                raise ValueError(f"{name}: unexpected action {action}")
            _check_params(action, row["params"], actions[action])

    errors = check_static(tables)  # Overlapping priority ties and duplicate exact keys.
    if errors:
        raise ValueError(errors[0])
    decisions = by_name["tbl_decision"]["entries"]
    if not decisions or any(e["params"]["class_id"] not in ids.values() for e in decisions):
        raise ValueError("Missing decision entries or undeclared class_id")
    policy = {e["match"]["meta.class_id"]["value"]: e for e in by_name["tbl_policy"]["entries"]}
    if policy.keys() != set(ids.values()):
        raise ValueError("Expected one policy per class")
    for label, cid in ids.items():
        row = policy[cid]
        expected = "act_forward" if label == "benign" else "act_drop"
        if tables["mode"] == "verify":
            expected = "act_mark"
            if row["params"].get("dscp") != marks[label]:
                raise ValueError(f"{label}: policy disagrees with dscp map")
        if row["action"] != expected:
            raise ValueError(f"{label}: expected policy {expected}")


def _bytes(value):
    """P4Runtime canonical unsigned bytestring (zero is one octet)."""
    return value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big")


class Encoder:
    def __init__(self, p4info):
        self.tables = {t.preamble.alias: t for t in p4info.tables}
        self.actions = {a.preamble.alias: a for a in p4info.actions}

    def entry(self, table_name: str, match: dict, action: str, params: dict,
              priority: int = 0, *, default: bool = False):
        """Encode a direct table action. A default write is distinct from a wildcard."""
        from p4.v1.p4runtime_pb2 import TableEntry

        table = self.tables.get(table_name)
        act = self.actions.get(action)
        if table is None or act is None or not any(r.id == act.preamble.id for r in table.action_refs):
            raise ValueError(f"P4Info: unknown table/action pair {table_name}/{action}")
        _check_params(action, params, {p.name: p.bitwidth for p in act.params})
        fields = table.match_fields
        if default:
            if match or priority or table.const_default_action_id:
                raise ValueError(f"{table_name}: invalid or immutable default")
        else:
            ternary = any(f.match_type == f.TERNARY for f in fields)
            _check_match(table_name, match, {f.name: f.bitwidth for f in fields}, ternary, priority)

        entry = TableEntry(table_id=table.preamble.id, is_default_action=default, priority=priority)
        entry.action.action.action_id = act.preamble.id
        for p in act.params:
            entry.action.action.params.add(param_id=p.id, value=_bytes(params[p.name]))
        if default:
            return entry
        for field in fields:
            pair = match[field.name]
            value = _bytes(pair["value"])
            if field.match_type == field.EXACT:
                entry.match.add(field_id=field.id).exact.value = value
            elif field.match_type == field.TERNARY:
                if pair["mask"]:  # P4Runtime omits don't-care fields, even for all-wildcard rows.
                    key = entry.match.add(field_id=field.id).ternary
                    key.value, key.mask = value, _bytes(pair["mask"])
            else:
                raise ValueError(f"{table_name}: unsupported match type for {field.name}")
        return entry

    def entries(self, tables: dict) -> list:
        """Preflight the compiled pipeline, including unused feature tables."""
        validate(tables)
        result = []
        for spec in tables["tables"]:
            name = spec["name"]
            table = self.tables.get(name)
            if table is None or len(spec["entries"]) > table.size:
                raise ValueError(f"P4Info: {name} missing or too small")
            keys = [{"field": f.name, "width": f.bitwidth} for f in table.match_fields]
            kind = spec["match_type"].upper()
            if keys != spec["key"] or any(f.match_type != getattr(f, kind) for f in table.match_fields):
                raise ValueError(f"P4Info: {name} key mismatch, rebuild for this bit_config")
            default = spec["default_action"]
            if default:
                result.append(self.entry(name, {}, **default, default=True))
            for row in spec["entries"]:
                result.append(self.entry(name, row["match"], row["action"], row["params"], row["priority"]))
        return result
