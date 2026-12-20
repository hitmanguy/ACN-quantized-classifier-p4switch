"""P4Runtime session for one local simple_switch_grpc instance."""
from contextlib import contextmanager
from queue import Empty, Queue
from threading import Thread

import grpc
from google.protobuf import text_format
from p4.config.v1 import p4info_pb2
from p4.v1 import p4runtime_pb2 as p4
from p4.v1.p4runtime_pb2_grpc import P4RuntimeStub

from p4_switch.loader import Encoder


def read_pipeline(build):
    info = text_format.Parse((build / "classifier.p4info.txtpb").read_text(), p4info_pb2.P4Info())
    return p4.ForwardingPipelineConfig(
        p4info=info, p4_device_config=(build / "classifier.json").read_bytes())


class Switch:
    def __init__(self, stub, device_id, config):
        self.stub = stub
        self.device_id = device_id
        self.config = config
        self.encoder = Encoder(config.p4info)
        self.election_id = p4.Uint128(low=1)
        self.requests = Queue()
        self.responses = Queue()

    def _receive(self, stream):
        try:
            for response in stream:
                self.responses.put(response)
        except grpc.RpcError as error:
            self.responses.put(error)
        finally:
            self.responses.put(ConnectionError("P4Runtime stream closed"))

    def _next(self, timeout):
        try:
            message = self.responses.get(timeout=timeout)
        except Empty:
            raise TimeoutError(f"No P4Runtime response from s{self.device_id}") from None
        if isinstance(message, Exception):
            raise message
        return message

    def arbitrate(self):
        stream = self.stub.StreamChannel(iter(self.requests.get, None))
        Thread(target=self._receive, args=(stream,), daemon=True).start()
        request = p4.StreamMessageRequest()
        request.arbitration.device_id = self.device_id
        request.arbitration.election_id.CopyFrom(self.election_id)
        self.requests.put(request)
        reply = self._next(5)
        if not reply.HasField("arbitration") or reply.arbitration.status.code:
            raise RuntimeError(f"Primary arbitration failed: {reply}")

    def install(self, entries):
        request = p4.SetForwardingPipelineConfigRequest(
            device_id=self.device_id, election_id=self.election_id,
            action=p4.SetForwardingPipelineConfigRequest.VERIFY_AND_COMMIT, config=self.config)
        self.stub.SetForwardingPipelineConfig(request, timeout=15)
        self.write(entries)

    def write(self, entries):
        request = p4.WriteRequest(device_id=self.device_id, election_id=self.election_id)
        for entry in entries:
            kind = p4.Update.MODIFY if entry.is_default_action else p4.Update.INSERT
            request.updates.add(type=kind).entity.table_entry.CopyFrom(entry)
        self.stub.Write(request, timeout=10)

    def packet_in(self, timeout=5):
        msg = self._next(timeout)
        if not msg.HasField("packet"):
            raise RuntimeError(f"Expected PacketIn, got {msg}")
        return msg.packet.payload

    def packet_out(self, frame):
        self.requests.put(p4.StreamMessageRequest(packet=p4.PacketOut(payload=frame)))

    def drops(self, index):
        request = p4.ReadRequest(device_id=self.device_id)
        counter = request.entities.add().counter_entry
        counter.counter_id = next(c.preamble.id for c in self.config.p4info.counters
                                  if c.preamble.alias == "drops")
        counter.index.index = index
        return next(e.counter_entry.data.packet_count
                    for reply in self.stub.Read(request, timeout=3) for e in reply.entities)


@contextmanager
def connect(device_id, config):
    """Use only the lab's loopback endpoint. Hold primary until the run ends."""
    with grpc.insecure_channel(f"127.0.0.1:{50050 + device_id}") as channel:
        grpc.channel_ready_future(channel).result(timeout=10)
        switch = Switch(P4RuntimeStub(channel), device_id, config)
        try:
            switch.arbitrate()
            yield switch
        finally:
            switch.requests.put(None)
