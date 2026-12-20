# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

"""Per-packet header feature extraction: pcap -> Parquet.

Usage (from the repo root):
    python ml_training/src/extract.py shared/data/Wednesday-WorkingHours.pcap --max-packets 100000
    python ml_training/src/extract.py shared/data/Wednesday-WorkingHours.pcap

One row per IPv4 packet. Feature columns follow shared/interfaces/features.yaml
(fields absent from a packet get the default, 0). ts / src_ip / dst_ip are kept ONLY
so label.py can map packets to flows; they must never be used as model features.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# (column name, tshark field). Verify names with: tshark -G fields | grep <name>
TSHARK_FIELDS = [
    ("ts", "frame.time_epoch"),
    ("src_ip", "ip.src"),
    ("dst_ip", "ip.dst"),
    ("proto", "ip.proto"),
    ("pkt_len", "ip.len"),            # IPv4 total length, NOT frame length
    ("ttl", "ip.ttl"),
    ("tcp_sport", "tcp.srcport"),
    ("tcp_dport", "tcp.dstport"),
    ("udp_sport", "udp.srcport"),
    ("udp_dport", "udp.dstport"),
    ("tcp_flags_raw", "tcp.flags"),   # hex string like 0x0002; masked to 8 bits below
    ("tcp_win", "tcp.window_size_value"),  # raw 16-bit header value (not scaled)
]
NAMES = [n for n, _ in TSHARK_FIELDS]
CHUNK_ROWS = 500_000


def build_cmd(pcap, max_packets=None):
    cmd = ["tshark", "-r", str(pcap), "-n", "-Y", "ip",
        "-o", "tcp.desegment_tcp_streams:FALSE",
        "-o", "ip.defragment:FALSE",
        "-o", "tcp.analyze_sequence_numbers:FALSE",
        "--disable-protocol", "ldap", "--disable-protocol", "cldap",
        "-T", "fields", "-E", "separator=,", "-E", "occurrence=f"]
    if max_packets:
        cmd += ["-c", str(max_packets)]
    for _, field in TSHARK_FIELDS:
        cmd += ["-e", field]
    return cmd


def _hex_to_int(series):
    return series.map(lambda v: int(v, 16) if isinstance(v, str) and v else 0)


def clean(df):
    """Raw tshark strings -> typed feature columns with defaults applied."""
    def num(col):
        return pd.to_numeric(df[col], errors="coerce").fillna(0)

    proto = num("proto").astype("int64")
    is_tcp, is_udp = proto == 6, proto == 17

    # Only trust L4 fields when the outer protocol matches. ICMP error messages embed
    # an inner IP/TCP header, which tshark could otherwise report as tcp.* fields.
    sport = num("tcp_sport").where(is_tcp, num("udp_sport").where(is_udp, 0))
    dport = num("tcp_dport").where(is_tcp, num("udp_dport").where(is_udp, 0))
    flags = (_hex_to_int(df["tcp_flags_raw"]) & 0xFF).where(is_tcp, 0)
    win = num("tcp_win").where(is_tcp, 0)

    return pd.DataFrame({
        "ts": pd.to_numeric(df["ts"], errors="coerce"),
        "src_ip": df["src_ip"],
        "dst_ip": df["dst_ip"],
        "proto": proto.astype("uint8"),
        "pkt_len": num("pkt_len").astype("uint16"),
        "sport": sport.astype("uint16"),
        "dport": dport.astype("uint16"),
        "tcp_flags": flags.astype("uint8"),
        "ttl": num("ttl").astype("uint8"),
        "tcp_win": win.astype("uint16"),
    })


def extract(pcap, out, max_packets=None):
    if shutil.which("tshark") is None:
        sys.exit("tshark not found: sudo apt install -y tshark")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    writer, total = None, 0
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen(build_cmd(pcap, max_packets), stdout=subprocess.PIPE,
                                stderr=err, text=True)
        try:
            reader = pd.read_csv(proc.stdout, names=NAMES, header=None, dtype=str,
                                 keep_default_na=False, chunksize=CHUNK_ROWS)
            for chunk in reader:
                table = pa.Table.from_pandas(clean(chunk), preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out, table.schema)
                writer.write_table(table)
                total += len(chunk)
                print(f"  {total:,} packets", file=sys.stderr)
        except pd.errors.EmptyDataError:
            pass
        finally:
            if writer is not None:
                writer.close()
        proc.wait()
        if proc.returncode != 0:
            err.seek(0)
            sys.exit(f"tshark failed (exit {proc.returncode}):\n{err.read()}")
    print(f"wrote {total:,} rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pcap")
    ap.add_argument("-o", "--out", default=None,
                    help="output parquet (default: ml_training/output/<pcap stem>.parquet)")
    ap.add_argument("--max-packets", type=int, default=None,
                    help="stop after about N packets (for quick tests)")
    args = ap.parse_args()
    out = args.out or f"ml_training/output/{Path(args.pcap).stem}.parquet"
    extract(args.pcap, out, args.max_packets)