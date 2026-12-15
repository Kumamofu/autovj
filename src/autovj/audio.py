"""Audio capture sources and the analysis pipeline.

Two source kinds feed the same feature pipeline:

* ``MicSource``      - any input device exposed by PortAudio (mic, line-in,
                       or a virtual loopback such as BlackHole / VB-Cable).
* ``SynthSource``    - a deterministic built-in "song" used for demos,
                       self-tests and CI; no hardware required.

Both produce :class:`autovj.features.AudioFeatures` objects that the
renderer consumes at frame rate.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .features import AudioFeatures, FeatureExtractor
from .beats import BeatDetector


def list_input_devices() -> list[dict]:
    """Return input-capable devices: {index, name, rate, hostapi}."""
    import sounddevice as sd

    out = []
    for idx, dev in enumerate(sd.query_devices()):
        if int(dev["max_input_channels"]) < 1:
            continue
        out.append(
            {
                "index": idx,
                "name": dev["name"],
                "rate": float(dev["default_samplerate"]),
                "hostapi": sd.query_hostapis(dev["hostapi"])["name"],
                "is_default": idx == sd.default.device[0],
            }
        )
    return out


@dataclass
class BeatInfo:
    beat: bool = False          # onset detected on the newest block
    pulse: float = 0.0          # 1.0 at onset, decays towards 0
    bpm: float = 0.0            # running estimate
    beats_since_scene: int = 0


class AudioEngine:
    """Shared frame loop state: latest features + beat detection.

    Works in two modes: realtime (a background thread pushes blocks) and
    offline ``push()`` for selftests.
    """

    def __init__(self, samplerate: int, blocksize: int = 1024):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.extractor = FeatureExtractor(samplerate, blocksize)
        self.detector = BeatDetector()
        self.latest_features = AudioFeatures()
        self.beat_info = BeatInfo()
        self.beat_count = 0
        self._lock = threading.Lock()
        self._pulse = 0.0
        self._t = 0.0

    # ---- pipeline -----------------------------------------------------
    def push(self, block: np.ndarray) -> None:
        """Process one mono float32 block of ``blocksize`` samples."""
        f = self.extractor.process(block)
        self._t += self.blocksize / self.samplerate
        f.time = self._t
        beat = self.detector.process(f)
        self._pulse = max(0.0, self._pulse - 0.08)
        if beat:
            self._pulse = 1.0
            self.beat_count += 1
        with self._lock:
            self.latest_features = f
            self.beat_info = BeatInfo(
                beat=beat,
                pulse=self._pulse,
                bpm=self.detector.bpm,
                beats_since_scene=self.beat_count,
            )

    def snapshot(self) -> tuple[AudioFeatures, BeatInfo]:
        with self._lock:
            return self.latest_features, self.beat_info

    # ---- lifecycle ----------------------------------------------------
    def start(self) -> None:  # overridden by sources
        pass

    def stop(self) -> None:
        pass


class MicSource(AudioEngine):
    """Live capture from a PortAudio input device."""

    def __init__(self, device: Optional[int], blocksize: int = 1024):
        import sounddevice as sd

        if device is None:
            device = sd.default.device[0]
        info = sd.query_devices(device, "input")
        super().__init__(int(info["default_samplerate"]), blocksize)
        self.device = int(device)
        self._device_name = info["name"]
        self._channels = min(int(info["max_input_channels"]), 2)
        self._stream = sd.InputStream(
            device=self.device,
            channels=self._channels,
            samplerate=self.samplerate,
            blocksize=blocksize,
            dtype="float32",
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        block = np.asarray(indata, dtype=np.float32).mean(axis=1)
        self.push(block)

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:  # pragma: no cover - best effort teardown
            pass

    @property
    def device_name(self) -> str:
        return self._device_name


class FileSource(AudioEngine):
    """Decode an audio file once, then stream it to the pipeline in
    realtime (looping). Works with anything libsndfile reads: wav, flac,
    ogg, and (with recent builds) mp3/m4a.
    """

    def __init__(self, path: str, blocksize: int = 1024):
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        super().__init__(sr, blocksize)
        mono = np.ascontiguousarray(data.mean(axis=1))
        if len(mono) < blocksize:  # pathological tiny file
            mono = np.pad(mono, (0, blocksize - len(mono)))
        self._data = mono
        self._pos = 0
        self.path = path
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _next_block(self) -> np.ndarray:
        n = self.blocksize
        end = self._pos + n
        if end < len(self._data):
            block = self._data[self._pos:end]
            self._pos = end
        else:  # wrap around seamlessly
            head = len(self._data) - self._pos
            block = np.concatenate((self._data[self._pos:], self._data[:n - head]))
            self._pos = n - head
        return block

    def start(self) -> None:
        def _loop() -> None:
            import time

            pace = self.blocksize / self.samplerate
            while not self._stop.is_set():
                t0 = time.perf_counter()
                self.push(self._next_block())
                time.sleep(max(0.0, pace - (time.perf_counter() - t0)))

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class SynthSource:
    """Deterministic electronic groove for demos and self-tests.

    Not an AudioEngine subclass: callers pull blocks via ``block()``.
    4-on-the-floor kick + offbeat hats + bass line + pad chord, ~128 BPM.
    """

    def __init__(self, samplerate: int = 44100, blocksize: int = 1024):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self._n = 0
        self.bpm = 128.0

    def block(self) -> np.ndarray:
        sr = self.samplerate
        n = self.blocksize
        t0 = self._n / sr
        t = t0 + np.arange(n, dtype=np.float64) / sr
        self._n += n

        beat = t * (self.bpm / 60.0)

        # kick: exp decay on each beat
        tb = t - np.floor(beat) / (self.bpm / 60.0)
        kick = np.exp(-tb * 28.0) * np.sin(2 * np.pi * (60 * np.exp(-tb * 6) + 30) * tb)

        # hat: noise burst on offbeats
        to = t - (np.floor(beat - 0.5) + 0.5) / (self.bpm / 60.0)
        rng = np.random.default_rng(self._n // n)
        hat = rng.standard_normal(n) * np.exp(-np.mod(to, 1e9) * 55.0) * 0.25

        # bass: alternating root/fifth 110 Hz pattern with slow filter sweep feel
        bar = np.floor(beat / 4).astype(np.int64)
        roots = np.array([55.0, 55.0, 73.4, 65.4])
        freq = roots[bar % 4]
        bass = np.sin(2 * np.pi * freq * t) * (0.5 + 0.4 * np.cos(beat * np.pi))

        # pad: detuned triad, slow tremolo
        pad = (
            np.sin(2 * np.pi * 220 * t)
            + np.sin(2 * np.pi * 277.2 * t)
            + np.sin(2 * np.pi * 329.6 * t)
        ) * 0.06 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.25 * t))

        # lead blip every 8 beats
        lead = np.sin(2 * np.pi * 880 * t) * np.exp(-(t - np.floor(beat / 8) * (60 / self.bpm) * 8) * 6.0) * 0.15
        lead *= np.floor(beat / 8) % 2 == 1

        mix = kick * 0.9 + hat + bass * 0.5 + pad + lead
        return np.clip(mix, -1.0, 1.0).astype(np.float32)


def make_demo_engine(samplerate: int = 44100, blocksize: int = 1024) -> tuple[AudioEngine, SynthSource]:
    """An engine fed by synthetic blocks in realtime (background thread)."""
    engine = AudioEngine(samplerate, blocksize)
    synth = SynthSource(samplerate, blocksize)
    stop = threading.Event()

    def _loop() -> None:
        while not stop.is_set():
            engine.push(synth.block())
            # pace roughly at realtime
            import time

            time.sleep(blocksize / samplerate * 0.98)

    thread = threading.Thread(target=_loop, daemon=True)

    def start() -> None:
        thread.start()

    def shutdown() -> None:
        stop.set()

    engine.start = start  # type: ignore[method-assign]
    engine.stop = shutdown  # type: ignore[method-assign]
    return engine, synth
