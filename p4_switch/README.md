# Task 2 — P4 switch and controller comparison

The BMv2 lab follows Figure 1 of the [project proposal](../ACN_Project_Proposal.pdf).
It loads the [Task 3 export](../tcam_compiler/README.md) and checks packets
against the original Python tree. The [switch contract](SEAM.md) describes
the table keys, packet defaults, actions and counter layout.

```text
h1, h2 (clients)     -- ports 1,2 --+
                                    s1:5 ------ 1:s2:2 ------ h5 (server)
h3, h4 (test hosts)  -- ports 3,4 --+
```

Both switches run `p4/classifier.p4`. Only traffic going to the server through
s1 port 5 gets classified. Static ARP and exact MAC routes avoid broadcasts.
The controller, when enabled, connects to BMv2 over loopback. Each command
creates its own Mininet network and tears it down on exit.

## Setup and first run

Use Linux with root access for Mininet, Python 3.11+ and the P4 toolchain.
The live checks used Ubuntu 24.04 on WSL2, p4c 1.2.5.20 and BMv2 1.15.9.
Use the [P4 compiler packages](https://github.com/p4lang/p4c#installing-p4c)
and [BMv2 packages](https://github.com/p4lang/behavioral-model#installing-bmv2)
or a P4 lab VM that has both. Run commands from the repository root.
The [Docker setup](docker/Dockerfile) is a separate development option.
Check for `simple_switch_grpc` and install the Task 2 Python dependencies
inside that environment before running the lab.

```bash
sudo apt install mininet iproute2 iputils-ping net-tools python3-venv
p4c-bm2-ss --version
simple_switch_grpc --version
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -r p4_switch/requirements.txt
python -m p4_switch.build
python -m p4_switch.build --sweep
python -m pytest -q p4_switch/tests
sudo "$VIRTUAL_ENV/bin/python" -m p4_switch.run ping
sudo "$VIRTUAL_ENV/bin/python" -m p4_switch.run verify
sudo env ACN_BMV2=1 "$VIRTUAL_ENV/bin/python" -m pytest -q -s p4_switch/tests/test_live.py
```

The default build reads `shared/interfaces/tables.json` and creates
`p4_switch/build/{widths.p4,classifier.json,classifier.p4info.txtpb}`. The example
has mixed precision. It keeps 16 bits for source port and TCP window and
uses 8 bits elsewhere. The sweep compiles separate b16, b8, b6 and b4
directories. It caps each field at native width and keeps all eight TCP flags.
Changing widths requires a matching model, table export and compiled pipeline.

The loader checks the feature schema, widths, masks, priority ties, actions,
class assignments, capacities and P4Info before writing. The runner also
checks Task 3's proof for the model/table pair by default. For a demo with
the same previously verified files, add `--skip-proof` to `p4_switch.run`.
This skips the exhaustive proof and keeps static validation, including
priority overlaps, model widths and P4Info checks. Run the full proof again
after changing the model or tables. BMv2 logs are in `p4_switch/logs/`.
Avoid concurrent runs on ports 50051 and 50052.

## Replay

`verify` sends 82 deterministic Ethernet frames including TCP, UDP, ICMP,
options and fragments. It sets an unused DSCP before sending and compares
the received IPv4 bytes with the expected tree mark and checksum. Missing
packets, incorrect marks or unexpected changes cause a nonzero exit.
The opt-in live tests additionally exercise four synthetic quantized trees
and all three full-precision Task 1 exports. These are switch agreement tests.

To replay a labelled capture, use `verify --pcap FILE --labels FILE` on the
same command line. Use complete, untagged Ethernet/IPv4 packets in PCAP or
PCAPNG format. The lab sets both ends of every link to an MTU of 16,384
bytes for large offloaded packets. A truncated or oversized IPv4 frame
stops the replay at that frame to keep labels aligned.
The reader skips non-IPv4 frames and rewrites the
Ethernet addresses for h3 and h5. Supply a CSV with a `label` column and one
class name per retained IPv4 frame in order. Remove unlabelled, ambiguous
or unsupported examples from both files together. An unknown label stops
the run. Label mismatches are printed separately because the model itself
can make mistakes.

For the binary Wednesday/Friday model, the original labels `dos`, `ddos`,
`portscan` and `bot` all correspond to the model's `dos` class. The harness
reports recall for each original attack type. Multiclass models keep their
own class labels.

## Trained models and timing

Use the same b16 build for all three exports. Select the model and its
training feature set from the following table.

| Training days | `name` | `--feature-set` |
| --- | --- | --- |
| Wednesday | `model_b16_d5` | `all_features` |
| Wednesday | `model_b16_d8_drop-ttl-sport` | `no_ttl_sport` |
| Wednesday and Friday | `model_b16_d14_drop-ttl-sport_wed-fri` | `no_ttl_sport` |

Use Task 3's default optimized export for the pooled tree. It uses 577 of
1,024 destination-port entries and 2,016 of 4,096 decision entries. The
`--naive` export exceeds both table capacities.

```bash
name=model_b16_d14_drop-ttl-sport_wed-fri
model=ml_training/models/$name.json
out=p4_switch/build/$name
python -m tcam_compiler.src.compile "$model" -o "$out.verify.json"
python -m tcam_compiler.src.compile "$model" --mode mitigate -o "$out.mitigate.json"
sudo "$VIRTUAL_ENV/bin/python" -m p4_switch.run verify --build p4_switch/build/b16 \
  --model "$model" --tables "$out.verify.json" --feature-set no_ttl_sport
sudo "$VIRTUAL_ENV/bin/python" -m p4_switch.run compare --build p4_switch/build/b16 \
  --model "$model" --tables "$out.mitigate.json" --trials 30 --feature-set no_ttl_sport
```

`compare` checks benign forwarding twice per mode, then uses fresh five-tuples.
In switch mode it sends one probe per trial and polls the counter. Controller
mode repeats probes while the reactive rule is being installed.
It times the interval from the first send until a
P4Runtime counter read confirms a data-plane drop. A controller miss must
reach Python and install a flow rule before a subsequent probe can count.
Each trial has its own counter. The reported medians include polling,
scheduling and virtual links, so interpret them as relative lab measurements.
Use 1–2048 trials. Both classes must occur among the generated probes.

## Friday replay demo

After preparing the pooled b16 build and verified export above, run from
the repository root with the local slice in `shared/data/`. The example
keeps repeat demo runs in a local CSV. Omit `--results` for an official run.

```bash
name=model_b16_d14_drop-ttl-sport_wed-fri
sudo "$VIRTUAL_ENV/bin/python" -m p4_switch.run verify --skip-proof \
  --model "ml_training/models/$name.json" --tables "p4_switch/build/$name.verify.json" \
  --build p4_switch/build/b16 --feature-set no_ttl_sport \
  --pcap shared/data/friday-viva.pcap --labels shared/data/friday-viva.csv \
  --results p4_switch/build/demo.csv > p4_switch/build/friday-demo.log && \
  tail -n 5 p4_switch/build/friday-demo.log
```

Run `bmv2-bf713325ddc2` uses the [CIC-IDS2017 Friday capture and flow labels](https://huggingface.co/datasets/bvsam/cic-ids-2017/tree/70bac6246d99cf046186a02e1cce6883e2ffe7ea).
The slice contains complete packet blocks from the 16 MiB starting at byte
7,665,338,320 of `pcap/Friday-WorkingHours.pcap` (7 July 2017,
19:02:11–19:02:25 UTC). Match IPv4 TCP/UDP packets in capture order to
`traffic_labels/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet`
by bidirectional five-tuple and UTC time using Task 1's minute window,
duration and one-second tolerance. Keep packets with one distinct matching
label. This leaves 12,328 packets, including 1,880 over 1,500 IP bytes.
The pooled model includes Friday in training, so these scores describe
this replay slice. The local log retains the full mismatch list. The capture
and label files stay local.

## Results

Each completed `ping`, `verify` or `compare` experiment appends a row to
`shared/interfaces/results.csv`. Use `--results p4_switch/build/local.csv` for
exploration. The live pytest suite writes to temporary CSVs. Run details
are saved locally in `p4_switch/logs/<run_id>.json`.

| Experiment | Reported result |
| --- | --- |
| `ping_pass` or `ping_fail` | The log includes percentage packet loss. |
| `verify_generated_*` or `verify_pcap_*` | The suffix records switch agreement and frame integrity. The log includes packet and mismatch counts. Labelled runs fill `accuracy` and `macro_f1` against the mapped labels. |
| `mitigation_ms` | One paired row contains both medians. The log includes raw millisecond samples for each mode. |

The dataset column identifies the training set. Probes are generated locally.
The leaf count comes from the loaded JSON, and the cost columns use Task 3's
classifier estimate. Accuracy and F1 are left blank for these timing runs.
The pooled JSON has 491 leaves. The 708-leaf tree from Task 1's accuracy
sweep is a separate fit, even though its width and depth match.

For interactive use, `python -m p4_switch.run cli` leaves the selected policy active
at a Mininet prompt. `python -m p4_switch.run controller` enables the reactive baseline.
Stateful inter-arrival features remain an optional extension.

## Fuzzing

`fuzz` sends random valid frames and deliberately damaged ones (truncated, wrong total length,
wrong header length, wrong IP version, wrong ethertype, flipped bits) to the switch one at a
time, and compares each with the Python reference. It needs tables exported in verify mode.

- Frames the reference accepts must come back with the expected DSCP mark and unchanged bytes.
  Any mismatch is a failure: the run exits nonzero and saves the frames to `p4_switch/logs/` as
  JSON and PCAP.
- Frames the reference rejects as malformed have no defined answer. What the switch did with
  them is printed for review and is not counted as a failure.

```bash
name=model_b16_d14_drop-ttl-sport_wed-fri
sudo "$VIRTUAL_ENV/bin/python" -m p4_switch.run fuzz --skip-proof --count 100 --seed 2 \
  --model "ml_training/models/$name.json" --tables "p4_switch/build/$name.verify.json" \
  --build p4_switch/build/b16 --feature-set no_ttl_sport --results p4_switch/build/local.csv
```

The same seed gives the same frames. Without `--skip-proof` the run also repeats the exhaustive
proof, which takes minutes.

| Run (pooled b16 depth-14 model, seed 2) | Valid frames agree | Malformed frames dropped | Malformed frames forwarded |
| --- | --- | --- | --- |
| 300 frames, with proof (about 4.5 min) | 200 of 200 | 75 of 100 | 25 of 100 |
| 100 frames, `--skip-proof` (13 s) | 63 of 63 | 25 of 37 | 12 of 37 |

Finding: the switch matches the tree on every valid frame, and drops wrong-ethertype,
wrong-version and bad-header-length frames. Its parser is more lenient than the reference on
frames with a wrong total length, truncation or flipped bits: some are classified and forwarded.
In verify mode the switch only marks, so a forwarded frame marked as an attack would be dropped
in mitigation mode, but one marked benign would pass. Mitigation-mode behaviour on these frames
has not been tested. The table proof does not cover parsing.

`python -m pytest -q p4_switch/tests/test_fuzz.py` checks the fuzzer offline against a fake switch.

## AI Assistance
Claude (Anthropic) assisted with the Docker setup, the `SEAM.md` draft, the differential fuzzer (`harness/fuzz.py`), and fixes in `harness/compare.py` and `tcam_compiler/src/fill_costs.py`; all changes were reviewed and run by Amitaash-Rao-R.
