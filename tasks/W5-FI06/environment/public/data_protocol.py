"""Small framed data transport used only INSIDE an untrusted worker process."""
import json
import os
import struct
import sys

MAX_MESSAGE = 16 * 1024 * 1024
HEADER = struct.Struct("!I")


class Channel:
    def __init__(self):
        self.input = sys.stdin.buffer
        self.output = os.fdopen(os.dup(1), "wb", buffering=0)
        # Model/library prints go to bounded diagnostics, never framing.
        os.dup2(2, 1)

    def _read(self, count):
        result = bytearray()
        while len(result) < count:
            data = self.input.read(count - len(result))
            if not data:
                raise EOFError()
            result.extend(data)
        return bytes(result)

    def receive(self):
        size = HEADER.unpack(self._read(HEADER.size))[0]
        if size > MAX_MESSAGE:
            raise ValueError("message size")
        return self._read(size)

    def send(self, payload):
        raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        if len(raw) > MAX_MESSAGE:
            raise ValueError("message size")
        packet = memoryview(HEADER.pack(len(raw)) + raw)
        offset = 0
        while offset < len(packet):
            sent = self.output.write(packet[offset:])
            if not sent:
                raise BrokenPipeError("protocol stream closed")
            offset += sent
