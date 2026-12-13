"""Compare time to the first observed switch drop on fresh five-tuples."""
from statistics import median
import time

from scapy.all import Ether, IP, TCP, UDP

from task2.controller.baseline import reactive
from task2.harness.replay import examples, receive
from task2.packets import predict


def probes(model, trials, offset=0):
    # The source address sets the flow key, the ID selects the measurement
    # counter. Neither is a model feature. Reserve half the counters per mode.
    if not 1 <= trials <= 2048:
        raise ValueError("Use 1..2048 trials")
    candidates = [f for f in examples() if isinstance(Ether(f)[IP].payload, (TCP, UDP))]
    benign = next((f for f in candidates if predict(model, f) == "benign"), None)
    blocked = next((f for f in candidates if predict(model, f) != "benign"), None)
    if not benign or not blocked:
        raise ValueError("The comparison requires probes of both classes")
    frames = []
    for i in range(trials):
        pkt = Ether(blocked)
        pkt[IP].src = f"10.1.{i // 254}.{1 + i % 254}"
        pkt[IP].id = offset + i
        del pkt[IP].chksum
        del pkt[IP].payload.chksum
        frames.append((pkt[IP].id, bytes(pkt)))
    return benign, frames


def measure(switch, tx, rx, benign, frames):
    for _ in range(2):  # PacketOut on the first benign miss, then the cached rule.
        tx.send(benign)
        if receive(rx, benign)[:len(benign)] != benign:
            raise RuntimeError("Benign packet was modified or a blocked packet escaped")
    samples = []
    for index, frame in frames:
        before = switch.drops(index)
        start = time.monotonic_ns()
        while True:
            tx.send(frame)
            if switch.drops(index) > before:
                samples.append((time.monotonic_ns() - start) / 1e6)
                break
            if time.monotonic_ns() - start > 2_000_000_000:
                raise TimeoutError("No switch drop observed in two seconds")
    return samples


def compare(switch, tx, rx, model, trials):
    direct = measure(switch, tx, rx, *probes(model, trials))
    with reactive(switch, model):
        control = measure(switch, tx, rx, *probes(model, trials, offset=2048))
    print(f"Median time to confirmed drop over {trials} trials (ms): "
          f"switch={median(direct):.3f} controller={median(control):.3f}")
    return {"switch": direct, "controller": control}
