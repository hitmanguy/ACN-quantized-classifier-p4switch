"""One frame in flight at a time. Keep switch agreement separate from label accuracy."""
import csv
from collections import Counter
from itertools import zip_longest
import socket
from struct import pack
import time

from scapy.all import Ether, ICMP, IP, TCP, UDP, RawPcapReader
from scapy.utils import checksum

from p4_switch.packets import LAB_MTU, features, predict

CLIENT = "02:00:00:00:00:03"
SERVER = "02:00:00:00:00:05"
ATTACK_TYPES = {"dos", "ddos", "portscan", "bot"}


def examples():
    """Deterministic boundary and header cases, including both sides of the stub split."""
    eth = Ether(src=CLIENT, dst=SERVER)
    ip = IP(src="10.0.0.3", dst="10.0.0.5", tos=3)
    for ttl in (60, 61, 63, 68):
        ip.ttl = ttl
        for dest in (80, 262, 263, 1023, 1024, 65535):
            for flags, window in [(2, 0), (0x192, 229), (16, 65535)]:
                yield bytes(eth / ip / TCP(sport=49153, dport=dest, flags=flags, window=window))
    for dest in (53, 1023, 1024, 65535):
        yield bytes(eth / ip / UDP(sport=5555, dport=dest) / b"data")
    yield bytes(eth / ip / ICMP())
    yield bytes(eth / ip / ICMP(type=3) / IP() / TCP(dport=4096))
    yield bytes(eth / IP(src=ip.src, dst=ip.dst, options=b"\x01\x01\x00\x00") / TCP(dport=1024))
    yield bytes(eth / IP(src=ip.src, dst=ip.dst, proto=6, frag=1) / (b"\xff" * 20))
    for size in (8, 16):
        first = IP(src=ip.src, dst=ip.dst, proto=6, flags="MF")
        yield bytes(eth / first / bytes(TCP(dport=1024, flags=0x12, window=411))[:size])


def pcap_frames(path):
    """Preserve every IP feature. Only replace Ethernet addresses for the lab."""
    with RawPcapReader(str(path)) as reader:
        macs = bytes.fromhex((SERVER + CLIENT).replace(":", ""))
        for number, (frame, info) in enumerate(reader, 1):
            # PCAPNG can specify a different link type for each interface.
            if getattr(info, "linktype", getattr(reader, "linktype", None)) != 1:
                raise ValueError(f"frame {number}: expected Ethernet PCAP or PCAPNG")
            if frame[12:14] == b"\x08\x00":
                if len(frame) - 14 > LAB_MTU:
                    raise ValueError(f"frame {number}: {len(frame) - 14} bytes after Ethernet "
                                     f"exceeds lab MTU {LAB_MTU}. Filter the frame and its label together.")
                if len(frame) < info.wirelen:
                    raise ValueError(f"frame {number}: truncated capture, expected {info.wirelen} bytes")
                yield macs + frame[12:]


def set_mark(frame, dscp):
    """Prepare a valid IPv4 checksum including any options, preserving the ECN bits."""
    out = bytearray(frame)
    out[15] = dscp << 2 | (out[15] & 3)
    out[24:26] = bytes(2)
    end = 14 + (out[14] & 15) * 4
    out[24:26] = pack("!H", checksum(bytes(out[14:end])))
    return bytes(out)


def receive(rx, frame, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rx.settimeout(max(0.001, deadline - time.monotonic()))
        try:
            data = rx.recv(65535)
        except socket.timeout:
            break
        if data[:14] == frame[:14]:
            return data
    raise TimeoutError("no matching Ethernet frame at the server")


def verify(tx, rx, model, tables, frames, labels=None, *, on_result=None):
    marks = tables["dscp"]
    # Task 1 retains the original attack type in the label CSV but exports
    # a single "dos" leaf class for the pooled Wednesday/Friday tree.
    pooled = (model.get("dataset", "") in {"cic-ids2017-wednesday-friday",
                                          "cic-ids2017-wednesday-friday-clean"}
              and set(marks) == {"benign", "dos"})
    attacks, flagged = Counter(), Counter()
    actual, predicted, correct = Counter(), Counter(), Counter()
    unmarked = next(n for n in range(64) if n not in marks.values())
    reverse = {v: k for k, v in marks.items()}
    count = errors = label_errors = 0
    if labels is not None:
        reader = csv.DictReader(labels)
        if "label" not in (reader.fieldnames or []):
            raise ValueError("Expected a label column in the replay CSV")
        pairs = zip_longest(frames, (row["label"] for row in reader))
    else:
        pairs = ((frame, None) for frame in frames)
    for count, (frame, label) in enumerate(pairs, 1):
        if frame is None or (labels is not None and label is None):
            raise ValueError("Expected one label per untagged IPv4 frame")
        if label is not None and label not in marks and not (pooled and label in ATTACK_TYPES):
            raise ValueError(f"packet {count}: unsupported label {label!r}")
        expected = predict(model, frame)
        # A missing policy must fail even if the expected DSCP is zero.
        probe = set_mark(frame, unmarked)
        tx.send(probe)
        try:
            observed = receive(rx, probe)
        except TimeoutError:
            observed = b""
        got = reverse.get(observed[15] >> 2, "unmarked") if observed else "lost"
        end = 14 + features(frame)["pkt_len"]
        if observed[:end] != set_mark(frame, marks[expected])[:end]:
            print(f"packet {count}: model={expected}, switch={got}, missing or changed bytes")
            errors += 1
        target = label
        if pooled and label in ATTACK_TYPES:
            target = "dos"
            attacks[label] += 1
            flagged[label] += int(got == target)
        if label is not None:
            actual[target] += 1
            if got in marks:
                predicted[got] += 1
            if target == got:
                correct[target] += 1
            else:
                print(f"packet {count}: label={label}, switch={got}")
                label_errors += 1
    if not count:
        raise ValueError("No IPv4 packets to verify")
    print(f"Switch vs tree and frame integrity: {count-errors}/{count}")
    macro_f1 = None
    if labels is not None:
        classes = actual.keys() | predicted.keys()
        macro_f1 = sum(2 * correct[c] / (actual[c] + predicted[c]) for c in classes) / len(classes)
        print(f"Switch vs labels: {count-label_errors}/{count}")
        print(f"Macro-F1: {macro_f1:.6f}")
        for kind in sorted(attacks):
            print(f"Recall for {kind}: {flagged[kind]}/{attacks[kind]}")
    if on_result is not None:
        on_result(packets=count, mismatches=errors,
                  label_errors=label_errors if labels is not None else None,
                  attacks=attacks, flagged=flagged, macro_f1=macro_f1,
                  actual=actual, predicted=predicted, correct=correct)
    if errors:
        raise RuntimeError(f"{errors} switch verification failure(s)")
    return count
