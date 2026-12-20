# AI-assisted (Claude); reviewed by Amitaash-Rao-R.
"""Differential fuzzing of the switch parser against the Python reference.

Random and mutated Ethernet/IPv4 frames are sent one at a time. Frames the
reference accepts must come back with the exact expected DSCP mark and the
original bytes. Frames the reference rejects as malformed have no defined
answer, so their outcome is only reported for review.
"""
from collections import Counter
import json
import random
import socket
from struct import error as StructError, pack

from scapy.utils import PcapWriter

from p4_switch.harness.replay import CLIENT, SERVER, receive, set_mark
from p4_switch.packets import predict

ETH = bytes.fromhex((SERVER + CLIENT).replace(":", ""))
SRC, DST = bytes([10, 0, 0, 3]), bytes([10, 0, 0, 5])
MAX_IP = 1480


def _port(rng):
    return rng.choice([0, 1, 22, 53, 80, 443, 1023, 1024, 4095, 4096, 8080, 49152, 65535,
                       rng.getrandbits(16)])


def _tcp(rng):
    words = rng.choice([5, 5, 5, 6, 8])
    flags = rng.choice([0, 2, 16, 18, 24, 0x29, 0xFF, rng.getrandbits(8)])
    window = rng.choice([0, 1, 229, 1024, 65535, rng.getrandbits(16)])
    head = pack("!HHIIBBHHH", _port(rng), _port(rng), rng.getrandbits(32), rng.getrandbits(32),
                words << 4, flags, window, 0, 0) + rng.randbytes((words - 5) * 4)
    if rng.random() < 0.15:  # short first fragment: only some TCP bytes present
        return head[:rng.randrange(len(head) + 1)], b""
    return head, rng.randbytes(rng.choice([0, 0, 1, 20, 100, 512, 1400]))


def _udp(rng):
    payload = rng.randbytes(rng.choice([0, 4, 40, 512, 1400]))
    head = pack("!HHHH", _port(rng), _port(rng), 8 + len(payload), 0)
    if rng.random() < 0.15:
        return head[:rng.randrange(9)], b""
    return head, payload


def _l4(rng, proto):
    if proto == 6:
        return _tcp(rng)
    if proto == 17:
        return _udp(rng)
    if proto == 1:
        return pack("!BBHI", rng.choice([0, 3, 8, 11]), rng.getrandbits(8), 0, rng.getrandbits(32)), \
            rng.randbytes(rng.choice([0, 8, 28]))
    return rng.randbytes(rng.randrange(65)), b""


def valid_frame(rng):
    """A structurally sound frame with randomized, boundary-biased header fields."""
    proto = rng.choice([6, 6, 6, 17, 17, 1, 0, 2, 47, 50, 132, 255])
    head, payload = _l4(rng, proto)
    body = (head + payload)[:MAX_IP - 60]
    words = rng.choice([5, 5, 5, 5, 6, 8, 15])
    frag = rng.choice([0, 0, 0, 0x4000, 0x2000, 1, 7, 100, 0x1FFF, 0x2001])
    ttl = rng.choice([0, 1, 2, 63, 64, 127, 128, 255, rng.getrandbits(8)])
    ip = pack("!BBHHHBBH4s4s", 0x40 | words, rng.getrandbits(8), words * 4 + len(body),
              rng.getrandbits(16), frag, ttl, proto, 0, SRC, DST) + rng.randbytes((words - 5) * 4)
    pad = bytes(rng.randrange(31)) if rng.random() < 0.3 else b""
    return (ETH + b"\x08\x00" + ip + body + pad)[:1514]


def mutate(rng, frame):
    """Return (kind, frame) with one structural or bit-level corruption."""
    out = bytearray(frame)
    kind = rng.choice(["truncate", "total_len", "ihl", "version", "ethertype", "bitflip", "bitflip"])
    if kind == "truncate":
        del out[rng.randrange(14, max(15, len(out))):]
    elif kind == "total_len":
        actual = len(out) - 14
        out[16:18] = pack("!H", rng.choice([0, 19, 20, actual - 1, actual + 1, actual + 100, 65535]) & 0xFFFF)
    elif kind == "ihl":
        out[14] = 0x40 | rng.randrange(16)
    elif kind == "version":
        out[14] = (rng.choice([0, 1, 5, 6, 15]) << 4) | (out[14] & 15)
    elif kind == "ethertype":
        out[12:14] = rng.choice([b"\x86\xdd", b"\x08\x06", b"\x81\x00", b"\x88\xa8", b"\x00\x00"])
    else:
        for _ in range(rng.randrange(1, 4)):
            spot = rng.randrange(14, min(len(out), 14 + 60))
            out[spot] ^= 1 << rng.randrange(8)
    return kind, bytes(out[:1514])


def frames(count, seed):
    rng = random.Random(seed)
    for _ in range(count):
        base = valid_frame(rng)
        yield ("valid", base) if rng.random() < 0.5 else mutate(rng, base)


def reference(model, frame):
    """The expected class, or None when the reference rejects the frame as malformed."""
    try:
        return predict(model, frame)
    except (ValueError, StructError):
        return None


def drain(rx):
    rx.settimeout(0.001)
    try:
        while True:
            rx.recv(65535)
    except (socket.timeout, BlockingIOError):
        pass


def _observe(tx, rx, probe, wait):
    drain(rx)
    tx.send(probe)
    try:
        return receive(rx, probe, timeout=wait)
    except TimeoutError:
        return None


def fuzz(tx, rx, model, tables, count, seed, log_dir, show=8):
    marks = tables["dscp"]
    reverse = {v: k for k, v in marks.items()}
    unmarked = next(n for n in range(64) if n not in marks.values())
    agree = 0
    failures, outcomes = [], Counter()
    for number, (kind, frame) in enumerate(frames(count, seed), 1):
        expected = reference(model, frame)
        probe = set_mark(frame, unmarked) if len(frame) > 26 else frame
        seen = _observe(tx, rx, probe, 0.25)
        if expected is None:
            if seen is None:
                outcome = "dropped"
            elif seen == probe:
                outcome = "forwarded unchanged"
            elif len(seen) > 15 and seen[15] >> 2 != probe[15] >> 2:
                outcome = "forwarded and marked " + reverse.get(seen[15] >> 2, "?")
            else:
                outcome = "forwarded but modified"
            outcomes[(kind, outcome)] += 1
            continue
        if seen is None:  # retry once with a long wait before calling it lost
            seen = _observe(tx, rx, probe, 1.5)
        end = 14 + int.from_bytes(frame[16:18], "big")
        want = set_mark(frame, marks[expected])[:end]
        if seen is not None and seen[:end] == want:
            agree += 1
            continue
        got = "lost" if seen is None else reverse.get(seen[15] >> 2, "unknown mark")
        failures.append({"packet": number, "kind": kind, "model": expected, "switch": got,
                         "frame": frame.hex(), "seen": seen.hex() if seen else None})
    valid = agree + len(failures)
    print(f"Fuzzed {count} frames (seed {seed}): {valid} accepted by the reference, "
          f"{count - valid} rejected as malformed")
    print(f"Reference-accepted: {agree}/{valid} agree with the switch")
    if outcomes:
        print("Reference-rejected frames, switch behaviour (for review, not failures):")
        for (kind, outcome), n in sorted(outcomes.items()):
            print(f"  {kind:10s} {outcome:32s} {n}")
    log_dir.mkdir(exist_ok=True)
    stem = log_dir / f"fuzz-{model.get('dataset', 'model')}-{seed}"
    stem.with_suffix(".json").write_text(json.dumps(
        {"seed": seed, "count": count, "failures": failures,
         "rejected_outcomes": {f"{k}|{o}": n for (k, o), n in outcomes.items()}}, indent=2))
    if failures:
        writer = PcapWriter(str(stem.with_suffix(".pcap")), linktype=1)
        for item in failures:
            writer.write(bytes.fromhex(item["frame"]))
        writer.close()
        for item in failures[:show]:
            print(f"packet {item['packet']} ({item['kind']}): model={item['model']}, "
                  f"switch={item['switch']}")
        print(f"Failing frames saved to {stem}.json and {stem}.pcap")
        raise RuntimeError(f"{len(failures)} fuzz disagreement(s)")
