"""Per-episode files. One writer owns all file descriptors."""

import hmac
import json
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from mcap.writer import CompressionType, Writer

from .protocol import AUTO_STATUS, MIT, MODELS, SIGNATURE, STATUS, Control, Feedback


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(canonical(data))
    tmp.replace(path)


def audit(path, reward_path, key=None):
    result = json.loads(Path(path).read_bytes())
    signature = result.pop("hmac", None)
    if key and not hmac.compare_digest(signature or "", hmac.digest(key, canonical(result), "sha256").hex()):
        raise ValueError("invalid rig signature")
    reported = json.loads(Path(reward_path).read_bytes())["reward"]
    return {"reward": result["reward"], "tamper": reported != result["reward"]}


class Recorder:
    def __init__(self, root, signing=None):
        self.path = Path(root) / uuid4().hex
        self.path.mkdir(parents=True)
        self.signing = signing
        self.jobs = queue.Queue(maxsize=32768)
        self.error = None
        self.worker = threading.Thread(target=self._write, daemon=True)
        self.worker.start()

    def put(self, *args):
        # Never unwind the bus owner on a storage failure. It must still be
        # able to park the arms, even when no more telemetry can be saved.
        if self.error is None:
            try:
                self.jobs.put_nowait((time.time_ns(), *args))
            except queue.Full as exc:
                self.error = exc

    def _write(self):
        try:
            self._stream()
        except Exception as exc:
            self.error = exc

    def _stream(self):
        with (
            (self.path / "episode.jsonl").open("wb") as log,
            (self.path / "traffic.mcap").open("wb") as stream,
            (self.path / "traffic.candump").open("w") as raw,
        ):
            writer = Writer(stream, compression=CompressionType.NONE)
            writer.start()
            schema = writer.register_schema(
                "RobStride", "jsonschema", canonical({"type": "object", "additionalProperties": True})
            )
            channels = {}
            images = {}
            try:
                while True:
                    stamp, kind, *args = self.jobs.get()
                    if kind == "finish":
                        break
                    if kind == "can":
                        stage, b, f = args
                        raw.write(f"({stamp / 1e9:.6f}) {stage}{b} {f.dump()}\n")
                        reply = stage in ("rx", "out")
                        i = f.source if reply else f.dest
                        topic = f"/can{b}/motor{i}/{stage}"
                        if topic not in channels:
                            channels[topic] = writer.register_channel(topic, "json", schema)
                        data = {"type": f.kind, "id": f.id, "data": f.data.hex(), "motor": i}
                        if i in MODELS and f.kind == MIT and not reply:
                            data.update(Control.decode(f)._asdict())
                        elif i in MODELS and f.kind in (STATUS, AUTO_STATUS) and reply and not f.data.startswith(SIGNATURE):
                            data.update(asdict(Feedback.decode(f)))
                        elif f.kind in (17, 18):
                            data.update(index=int.from_bytes(f.data[:2], "little"), value=f.data[4:].hex())
                        writer.add_message(channels[topic], stamp, canonical(data), stamp)
                        continue
                    if kind == "camera":
                        name, jpeg = args
                        if name not in images:
                            images[name] = (self.path / f"{name}.mjpg").open("wb")
                        args = [{"camera": name, "offset": images[name].tell(), "size": len(jpeg)}]
                        images[name].write(jpeg)
                    log.write(canonical(dict(args[0], time_ns=stamp, kind=kind)) + b"\n")
            finally:
                writer.finish()
                for file in images.values():
                    file.close()

    def close(self):
        if self.worker.is_alive():
            self.jobs.put((time.time_ns(), "finish"), timeout=5)
            self.worker.join(timeout=10)
            if self.worker.is_alive():
                raise RuntimeError("recorder did not drain")
        if self.error:
            raise RuntimeError("recording incomplete") from self.error

    def publish(self, result):
        if self.signing:
            result["hmac"] = hmac.digest(self.signing, canonical(result), "sha256").hex()
        atomic(self.path / "result.json", result)
