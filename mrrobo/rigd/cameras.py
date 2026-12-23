"""MJPEG passthrough and v4l2loopback sinks. No capture or encoding on the CAN path."""

import os
import queue
import subprocess
import threading
import time

from .scene import VIEWS


def configure(device, *options):
    subprocess.run(["v4l2-ctl", "-d", device, *options], check=True, timeout=5)


def frames(stream):
    pending = bytearray()
    while chunk := stream.read1(65536):
        pending.extend(chunk)
        while (end := pending.find(b"\xff\xd9")) >= 0:
            frame = bytes(pending[: end + 2])
            del pending[: end + 2]
            if not frame.startswith(b"\xff\xd8"):
                raise ValueError("invalid camera stream")
            yield frame
        if len(pending) > 4_000_000:
            raise ValueError("oversized camera frame")


class Cameras:
    def __init__(self, record, scene, outputs, inputs=None, camera_dir=None):
        self.camera_dir = camera_dir
        if camera_dir:
            camera_dir.mkdir(parents=True, exist_ok=True)
            for name in VIEWS:
                (camera_dir / (name + ".jpg")).unlink(missing_ok=True)
        self.record = record
        self.scene = scene
        self.jobs = queue.Queue(maxsize=2)
        self.outputs = {}
        self.sources = []
        self.threads = []
        self.error = None
        self.ready = set()
        self.last_frame = dict.fromkeys(VIEWS, time.monotonic())
        self.closed = False
        try:
            for name, dev in zip(VIEWS, outputs):
                configure(
                    dev, "--set-fmt-video-out=width=1280,height=720,pixelformat=MJPG", "--set-output-parm=30"
                )
                configure(dev, "-c", "keep_format=1,sustain_framerate=1,timeout=1000")
                self.outputs[name] = os.open(dev, os.O_WRONLY | os.O_NONBLOCK)
            if inputs:
                for name, dev in zip(VIEWS, inputs, strict=True):
                    configure(
                        dev,
                        "-c",
                        "auto_exposure=1,exposure_time_absolute=150,white_balance_automatic=0,white_balance_temperature=4500",
                    )
                    proc = subprocess.Popen(
                        [
                            "ffmpeg",
                            "-loglevel",
                            "error",
                            "-f",
                            "v4l2",
                            "-input_format",
                            "mjpeg",
                            "-video_size",
                            "1280x720",
                            "-framerate",
                            "30",
                            "-i",
                            dev,
                            "-c:v",
                            "copy",
                            "-f",
                            "mjpeg",
                            "-",
                        ],
                        stdout=subprocess.PIPE,
                    )
                    self.sources.append(proc)
                    self._launch(self.capture, name, proc)
            else:
                self._launch(self.render)
        except Exception:
            self.close()
            raise

    def _launch(self, fn, *args):
        def run():
            try:
                fn(*args)
            except Exception as exc:
                if not self.closed:
                    self.error = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.threads.append(thread)

    def write(self, name, data):
        if name in self.outputs and os.write(self.outputs[name], data) != len(data):
            raise OSError("short MJPEG write")
        if self.camera_dir:
            tmp = self.camera_dir / (name + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(self.camera_dir / (name + ".jpg"))
        self.record.put("camera", name, data)
        self.last_frame[name] = time.monotonic()
        self.ready.add(name)

    def capture(self, name, proc):
        for frame in frames(proc.stdout):
            self.write(name, frame)
        raise OSError(f"{name} camera disconnected")

    def render(self):
        while (snapshot := self.jobs.get()) is not None:
            for name, data in self.scene.render(snapshot):
                self.write(name, data)

    def submit(self, guard):
        if not self.jobs.full():
            self.jobs.put_nowait(self.scene.snapshot(guard))

    def close(self):
        self.closed = True
        for proc in self.sources:
            proc.terminate()
            try:
                proc.wait(2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if not self.sources and self.threads and self.threads[0].is_alive():
            self.jobs.put(None, timeout=3)
        for thread in self.threads:
            thread.join(3)
        for fd in self.outputs.values():
            os.close(fd)
