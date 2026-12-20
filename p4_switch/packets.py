"""Decode untagged Ethernet/IPv4 frames for replay and the controller baseline."""

from struct import unpack_from

from tcam_compiler.src.tree_parse import eval_tree, feature_bits, load_features

_SCHEMA = load_features()
_ETH_LEN = 14
LAB_MTU = 16384  # Includes large offloaded IPv4 packets from CIC-IDS2017 captures.


def features(frame: bytes) -> dict[str, int]:
    """Extract the seven native-width features from the outer IPv4 packet."""
    if len(frame) < _ETH_LEN + 20 or frame[12:14] != b"\x08\x00":
        raise ValueError("expected an Ethernet/IPv4 frame")
    version_ihl, length, frag, ttl, proto = unpack_from("!BxH2xHBB", frame, _ETH_LEN)
    ihl = (version_ihl & 0xF) * 4
    if version_ihl >> 4 != 4 or not 20 <= ihl <= length <= len(frame) - _ETH_LEN:
        raise ValueError("invalid or truncated IPv4 packet")

    sport = dport = flags = window = 0
    # Offset zero includes the first fragment even if More Fragments is set.
    available = length - ihl
    has_ports = (proto == 6 and available >= 4) or (proto == 17 and available >= 8)
    if (frag & 0x1FFF) == 0 and has_ports:
        l4 = _ETH_LEN + ihl
        sport, dport = unpack_from("!HH", frame, l4)
        if proto == 6 and available >= 16:
            flags, window = unpack_from("!BH", frame, l4 + 13)
    return {
        "pkt_len": length, "proto": proto, "sport": sport, "dport": dport,
        "tcp_flags": flags, "ttl": ttl, "tcp_win": window,
    }


def predict(model: dict, frame: bytes) -> str:
    """Evaluate the exported tree independently of the compiled switch tables."""
    bits = feature_bits(model, _SCHEMA)
    quantized = {
        name: value >> (_SCHEMA["features"][name]["width"] - bits[name])
        for name, value in features(frame).items()
    }
    return eval_tree(model["tree"], quantized)


def flow_match(frame: bytes) -> dict:
    """Build the controller's directional exact match with full-width ports."""
    raw = features(frame)
    src, dst = unpack_from("!II", frame, _ETH_LEN + 12)
    return {
        "hdr.ipv4.srcAddr": {"value": src},
        "hdr.ipv4.dstAddr": {"value": dst},
        "hdr.ipv4.protocol": {"value": raw["proto"]},
        "meta.sport": {"value": raw["sport"]},
        "meta.dport": {"value": raw["dport"]},
    }
