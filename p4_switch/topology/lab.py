"""An isolated, static-L2 Mininet lab. Only s1's port 5 runs the classifier."""
from contextlib import contextmanager
import ctypes
import os
import socket
import subprocess
import time

from mininet.net import Mininet
from mininet.node import Switch

from p4_switch.build import TASK
from p4_switch.packets import LAB_MTU

# Host 1/2 = normal clients, 3/4 = test senders, 5 = server.
SERVER = 5


def mac(host):
    return f"02:00:00:00:00:{host:02x}"


def routes(encoder, device):
    ports = [1, 2, 3, 4, 5] if device == 1 else [1, 1, 1, 1, 2]
    return [
        encoder.entry("tbl_l2", {"hdr.ethernet.dstAddr": {"value": int(mac(h).replace(":", ""), 16)}},
                      "set_port", {"port": port})
        for h, port in enumerate(ports, start=1)
    ]


class BMv2(Switch):
    process = None

    def start(self, controllers):
        device = int(self.dpid, 16)
        grpc_port = 50050 + device
        # Never attach to an unrelated switch already listening on this port.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", grpc_port))
        args = ["simple_switch_grpc", "--device-id", str(device),
                "--thrift-port", str(9090 + device), "--no-p4"]
        for port, intf in self.intfs.items():
            if port > 0:
                args.extend(["-i", f"{port}@{intf.name}"])
        args.extend(["--", "--grpc-server-addr", f"127.0.0.1:{grpc_port}", "--cpu-port", "255"])
        log = TASK / "logs" / f"{self.name}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("w") as stream:
            self.process = self.popen(args, stdout=stream, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 10
        while self.process.poll() is None and time.monotonic() < deadline:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", grpc_port)) == 0:
                    return
            time.sleep(0.05)
        raise RuntimeError(f"{self.name} failed to start. See {log}")

    def stop_process(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


@contextmanager
def network():
    if os.geteuid():
        raise PermissionError("Mininet needs root in a Linux lab environment")
    net = Mininet(controller=None, switch=BMv2, autoStaticArp=True, build=False)
    try:
        edge, transit = net.addSwitch("s1"), net.addSwitch("s2")
        for h in range(1, SERVER + 1):
            host = net.addHost(f"h{h}", ip=f"10.0.0.{h}/24", mac=mac(h))
            net.addLink(host, transit if h == SERVER else edge, port2=2 if h == SERVER else h)
        net.addLink(edge, transit, port1=5, port2=1)
        net.build()
        # Set both ends in their own namespaces before BMv2 opens the interfaces.
        for link in net.links:
            for intf in (link.intf1, link.intf2):
                error = intf.cmd("ip", "link", "set", "dev", intf.name, "mtu", str(LAB_MTU))
                if error:
                    raise RuntimeError(f"Cannot set MTU on {intf.name}: {error.strip()}")
        net.start()
        yield net
    finally:
        # Mininet removes links before calling Switch.stop(). Stop BMv2's
        # interface monitors first so they never poll deleted devices.
        for switch in net.switches:
            switch.stop_process()
        net.stop()


def host_socket(host, *, receive=False):
    """Open a raw socket in a Mininet host, then immediately restore this thread's namespace."""
    # libc also works on Python 3.11, which predates os.setns.
    setns = ctypes.CDLL(None, use_errno=True).setns

    def enter(fd):
        if setns(fd, 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))

    with open("/proc/thread-self/ns/net", "rb") as original, open(f"/proc/{host.pid}/ns/net", "rb") as ns:
        enter(ns.fileno())
        try:
            sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0800) if receive else 0)
            sock.bind((host.defaultIntf().name, 0))
            return sock
        finally:
            enter(original.fileno())
