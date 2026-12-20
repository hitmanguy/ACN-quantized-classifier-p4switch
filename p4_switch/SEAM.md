# Task 2 switch contract

This implements the Task 2 draft for BMv2 v1model using
[features.yaml v2](../shared/interfaces/features.yaml) and
[Task 3 tables.json v1](../tcam_compiler/README.md).

## Pipeline

parser -> quantize -> 7 feature tables -> decision table -> policy table -> egress

The classifier metadata in `meta_t` consists of `bit<b> q_<feat>` at the
generated width, `bit<8> code_<feat>` and `bit<8> class_id`.

## Classifier

`tbl_l2` chooses a port by exact destination MAC. Only IPv4 frames bound for
s1's port 5 enter the classifier. The switch leaves TTL unchanged. s2 uses
only ports 1 and 2, so it preserves the first switch's decision. Unknown MACs
and parser errors are dropped.

For each feature `f`, keep the top `bit_config[f]` bits in `meta.q_<f>`.
Each `tbl_<f>` has one ternary key on this field and calls
`set_code_<f>(bit<8> code)` to write `meta.code_<f>`. The default code is 0.
The key order below also defines the seven ternary fields in `tbl_decision`.

| Feature | Input | Native bits | Absent value |
| --- | --- | ---: | ---: |
| pkt_len | IPv4 total length, excluding Ethernet | 16 | 0 |
| proto | IPv4 protocol | 8 | 0 |
| sport | TCP or UDP source port | 16 | 0 |
| dport | TCP or UDP destination port | 16 | 0 |
| tcp_flags | low byte of TCP flags, always 8 bits | 8 | 0 |
| ttl | IPv4 TTL | 8 | 0 |
| tcp_win | unscaled TCP window | 16 | 0 |

Non-first fragments and ICMP have no transport features. UDP has no TCP fields.
The parser skips IPv4 options and uses IPv4 length to exclude Ethernet padding.
A short first TCP fragment supplies ports at four bytes and flags/window at
16 bytes. The switch uses the outer IPv4 header for ICMP errors.

`tbl_decision` writes `meta.class_id` via `set_class(bit<8> class_id)`.
`tbl_policy` matches it exactly. Verify mode selects `act_mark(bit<6> dscp)`
and updates the IPv4 checksum while preserving ECN. Mitigation selects
`act_forward()` for benign and `act_drop()` otherwise. Class IDs and marks
come from the export. The standard pairs are benign 0/0, dos 1/8, portscan
2/16 and bruteforce 3/24. The pooled Wednesday/Friday model exports **two**
classes. Its `dos` class covers dos, ddos, portscan and bot. All four use
ID 1 and DSCP 8 for that model. A separate portscan class uses 2/16 only
when present in the exported class map.

Ternary matches use `{"value": v, "mask": m}` and match when
`(field & m) == v`. Higher priority wins. P4Runtime omits zero-mask fields. A row with
all zero masks is still an INSERT with positive priority. Default actions
are separate MODIFY requests. Exact keys use `{"value": v}` and priority zero.

## Controller path and counters

Before quantization, `tbl_flow` matches the directional IPv4 five-tuple exactly
with full-width ports. Its normal default `NoAction` enters the classifier.
The controller mode default `act_to_cpu()` punts misses to port 255. PacketIn
and PacketOut carry plain Ethernet frames. Packets from port 255 bypass
classification. The controller installs an allow or drop entry and returns a
benign first packet via PacketOut. The 4,096 entries last for the lab session.
Later packets use the first decision even if other headers change.

`drops[ipv4.identification[11:0]]` counts policy and flow drops. The comparison
uses distinct IDs in 0–2047 and 2048–4095 for switch and controller trials.
These counters measure isolated probes.

## Registers (stretch, later)

The proposed flow features use `reg_pkt_count[65536]` and `reg_last_ts[65536]`
indexed by `crc16(5-tuple)`. They remain outside the seven-feature model.
