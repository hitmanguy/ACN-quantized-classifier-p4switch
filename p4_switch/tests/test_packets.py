from pathlib import Path
from struct import pack

import pytest

from p4_switch.packets import features, flow_match, predict
from tcam_compiler.src.tree_parse import load_model


MODEL = load_model(Path(__file__).resolve().parents[2] / "shared/interfaces/model.json")
TCP = pack("!HHIIBBHHH", 49153, 443, 0, 0, 0x51, 0x92, 32769, 0, 0)


def frame(proto, payload, *, frag=0, options=b""):
    eth = bytes(12) + b"\x08\x00"
    ip = pack("!BBHHHBBHII", 0x45 + len(options) // 4, 0, 20 + len(options) + len(payload),
              0, frag, 61, proto, 0, 0xC0000201, 0xC6336402)
    return eth + ip + options + payload


def test_tcp_first_fragment_with_ip_options_and_ns_flag():
    pkt = frame(6, TCP + bytes(4), frag=0x2000, options=b"\x01\x01\x00\x00")
    assert features(pkt) == {
        "pkt_len": 48, "proto": 6, "sport": 49153, "dport": 443,
        "tcp_flags": 0x92, "ttl": 61, "tcp_win": 32769,
    }
    assert flow_match(pkt) == {
        "hdr.ipv4.srcAddr": {"value": 0xC0000201},
        "hdr.ipv4.dstAddr": {"value": 0xC6336402},
        "hdr.ipv4.protocol": {"value": 6},
        "meta.sport": {"value": 49153},
        "meta.dport": {"value": 443},
    }


def test_udp_ignores_ethernet_padding():
    pkt = frame(17, pack("!HHHH", 5353, 53, 8, 0)) + bytes(18)
    assert features(pkt) == {
        "pkt_len": 28, "proto": 17, "sport": 5353, "dport": 53,
        "tcp_flags": 0, "ttl": 61, "tcp_win": 0,
    }


@pytest.mark.parametrize("pkt", [
    frame(1, b"\x03\x03" + bytes(6) + frame(6, TCP)[14:]),
    frame(6, TCP, frag=1),
    frame(17, TCP, frag=0x2001),
])
def test_icmp_inner_headers_and_later_fragments_are_ignored(pkt):
    raw = features(pkt)
    assert all(raw[f] == 0 for f in ("sport", "dport", "tcp_flags", "tcp_win"))


@pytest.mark.parametrize("length,port,expected", [
    (4095, 1023, "benign"), (4095, 1024, "dos"), (4096, 1024, "benign"),
])
def test_stub_quantized_boundaries(length, port, expected):
    udp = pack("!HHHH", 12345, port, length - 20, 0) + bytes(length - 28)
    assert predict(MODEL, frame(17, udp)) == expected


@pytest.mark.parametrize("pkt", [
    b"", bytes(60), frame(6, TCP)[:-1],
])
def test_invalid_frames_do_not_produce_predictions(pkt):
    with pytest.raises(ValueError):
        predict(MODEL, pkt)


@pytest.mark.parametrize("size,flags,window", [(8, 0, 0), (16, 0x92, 32769)])
def test_short_first_tcp_fragment(size, flags, window):
    raw = features(frame(6, TCP[:size], frag=0x2000) + bytes(32))
    assert (raw["sport"], raw["dport"]) == (49153, 443)
    assert (raw["tcp_flags"], raw["tcp_win"]) == (flags, window)


def test_short_udp_does_not_read_padding():
    raw = features(frame(17, b"") + b"\xff" * 26)
    assert raw["sport"] == raw["dport"] == 0
