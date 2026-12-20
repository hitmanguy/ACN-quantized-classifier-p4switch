"""Reactive first-packet classification for the local comparison."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import logging
from threading import Event

from p4_switch.packets import flow_match, predict


class Controller:
    def __init__(self, switch, model):
        self.switch = switch
        self.model = model
        self.flows = {}

    def handle(self, frame):
        try:
            match = flow_match(frame)
        except ValueError as exc:
            logging.warning("Skipping malformed PacketIn: %s", exc)
            return
        key = tuple(field["value"] for field in match.values())
        # Several packets may be punted before the first write completes.
        if key not in self.flows:
            allow = predict(self.model, frame) == "benign"
            action = "act_forward" if allow else "act_drop"
            entry = self.switch.encoder.entry("tbl_flow", match, action, {})
            self.switch.write([entry])
            self.flows[key] = allow
        if self.flows[key]:
            self.switch.packet_out(frame)

    def run(self, stop):
        while not stop.is_set():
            try:
                frame = self.switch.packet_in(timeout=0.1)
            except TimeoutError:
                continue
            self.handle(frame)


@contextmanager
def reactive(switch, model):
    """Enable the controller for the remainder of a fresh lab session."""
    switch.write([switch.encoder.entry("tbl_flow", {}, "act_to_cpu", {}, default=True)])
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        listener = pool.submit(Controller(switch, model).run, stop)
        try:
            yield
        finally:
            stop.set()
            listener.result()
