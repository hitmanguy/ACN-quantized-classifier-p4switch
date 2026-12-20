"""Compile one BMv2 pipeline for a tables.json, or build the width sweep."""
import argparse
import json
from pathlib import Path
import subprocess

from p4_switch.loader import validate
from tcam_compiler.src.tree_parse import FEATURE_ORDER, REPO_ROOT, load_features

TASK = REPO_ROOT / "p4_switch"
SHARED = REPO_ROOT / "shared" / "interfaces"
BUILD = TASK / "build"


def sweep_configs():
    spec = load_features()
    for width in spec["experiment_bits"]:
        yield width, {
            f: min(width, s["width"]) if s["sweep"] else s["width"]
            for f, s in spec["features"].items()
        }


def compile_p4(bits, out):
    out.mkdir(parents=True, exist_ok=True)
    header = "".join(f"#define B_{f.upper()} {bits[f]}\n" for f in FEATURE_ORDER)
    (out / "widths.p4").write_text(header)
    subprocess.run([
        "p4c-bm2-ss", "--std", "p4-16", "-I", str(out),
        "--p4runtime-files", str(out / "classifier.p4info.txtpb"),
        "-o", str(out / "classifier.json"), str(TASK / "p4" / "classifier.p4"),
    ], check=True)
    print(f"Built {out} for {bits}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--tables", type=Path, default=SHARED / "tables.json")
    src.add_argument("--sweep", action="store_true", help="Compile all experiment widths")
    parser.add_argument("--out", type=Path, default=BUILD)
    args = parser.parse_args()
    if args.sweep:
        for width, bits in sweep_configs():
            compile_p4(bits, args.out / f"b{width}")
    else:
        tables = json.loads(args.tables.read_text())
        validate(tables)
        compile_p4(tables["bit_config"], args.out)


if __name__ == "__main__":
    main()
