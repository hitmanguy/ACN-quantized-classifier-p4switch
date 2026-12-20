"""Load a verified Task 3 export into a fresh two-switch BMv2 lab."""
import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path

from p4_switch.build import BUILD, SHARED, TASK
from p4_switch.controller.baseline import reactive
from p4_switch.harness.compare import compare
from p4_switch.harness.fuzz import fuzz
from p4_switch.harness.replay import examples, pcap_frames, verify
from p4_switch.harness.results import record
from p4_switch.loader import Encoder, validate
from p4_switch.runtime import connect, read_pipeline
from p4_switch.topology.lab import host_socket, network, routes
from tcam_compiler.src.tree_parse import feature_bits, load_features
from tcam_compiler.src.verify import prove


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["ping", "verify", "compare", "fuzz", "cli", "controller"])
    parser.add_argument("--model", type=Path, default=SHARED / "model.json")
    parser.add_argument("--tables", type=Path, default=SHARED / "tables.json")
    parser.add_argument("--build", type=Path, default=BUILD)
    parser.add_argument("--pcap", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--skip-proof", action="store_true",
                        help="Skip the exhaustive proof for a previously verified model/table pair. "
                             "Keep static validation and P4Info checks.")
    parser.add_argument("--count", type=int, default=300, help="Frames to fuzz")
    parser.add_argument("--seed", type=int, default=1, help="Fuzzer seed")
    parser.add_argument("--feature-set", default="", help="Training feature set for the results row")
    parser.add_argument("--results", type=Path, default=SHARED / "results.csv")
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    tables = json.loads(args.tables.read_text())
    validate(tables)
    mode = {"verify": "verify", "compare": "mitigate", "fuzz": "verify"}.get(args.command)
    if mode and mode != tables["mode"]:
        parser.error(f"{args.command} requires tables compiled with --mode {mode}")
    if args.command != "verify" and (args.labels or args.pcap):
        parser.error("PCAP and labels apply only to verify")
    if model["version"] != 1 or feature_bits(model, load_features()) != tables["bit_config"]:
        parser.error("Expected a v1 model matching the tables' bit_config")
    if args.skip_proof:
        print("Skipping exhaustive proof. Static table validation passed.")
    elif not prove(model, tables, brute_force=False)["passed"]:
        parser.error("Task 3 proof failed for this model and table pair")

    config = read_pipeline(args.build)
    encoder = Encoder(config.p4info)
    entries = encoder.entries(tables)
    edge_rules = entries + routes(encoder, 1)
    transit_rules = routes(encoder, 2)
    save = partial(record, args.results, model, tables, TASK / "logs", args.feature_set,
                   proof_skipped=args.skip_proof)
    with ExitStack() as stack:
        net = stack.enter_context(network())
        if args.command in ("verify", "compare", "fuzz"):
            tx = stack.enter_context(host_socket(net["h3"]))
            rx = stack.enter_context(host_socket(net["h5"], receive=True))
        transit = stack.enter_context(connect(2, config))
        edge = stack.enter_context(connect(1, config))
        transit.install(transit_rules)
        edge.install(edge_rules)
        if args.command == "ping":
            loss = net.pingAll(timeout=1)
            save("ping_fail" if loss else "ping_pass", loss_percent=loss)
            if loss:
                raise RuntimeError("Ping loss (use verify mode for connectivity tests)")
        elif args.command == "verify":
            frames = pcap_frames(args.pcap) if args.pcap else examples()
            labels = stack.enter_context(args.labels.open(newline="")) if args.labels else None
            experiment = "verify_pcap" if args.pcap else "verify_generated"
            verify(tx, rx, model, tables, frames, labels, on_result=partial(
                save, experiment, pcap=args.pcap.name if args.pcap else None,
                labels=args.labels.name if args.labels else None))
        elif args.command == "fuzz":
            fuzz(tx, rx, model, tables, args.count, args.seed, TASK / "logs")
        elif args.command == "compare":
            samples = compare(edge, tx, rx, model, args.trials)
            save("mitigation_ms", samples_ms=samples)
        else:
            from mininet.cli import CLI
            if args.command == "controller":
                stack.enter_context(reactive(edge, model))
            CLI(net)


if __name__ == "__main__":
    main()
