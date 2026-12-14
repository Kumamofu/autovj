"""Per-block audio feature extraction: bands, log spectrum, waveform, flux."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AudioFeatures:
    rms: float = 0.0
    bands: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))  # low/mid/high
    spectrum: np.ndarray = field(default_factory=lambda: np.zeros(64, np.float32))  # 0..1, log spaced
    waveform: np.ndarray = field(default_factory=lambda: np.zeros(256, np.float32))
    centroid: float = 0.0  # 0..1 of audible range
    flux: float = 0.0      # spectral novelty


class FeatureExtractor:
    def __init__(self, samplerate: int, blocksize: int = 1024, n_bars: int = 64):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.n_bars = n_bars
        self._hann = np.hanning(blocksize).astype(np.float32)
        freqs = np.fft.rfftfreq(blocksize, 1.0 / samplerate)
        self._freqs = freqs
        # log-spaced bin edges from 30 Hz to min(12 kHz, Nyquist)
        hi = min(12000.0, samplerate / 2 * 0.95)
        edges = np.geomspace(30.0, hi, n_bars + 1)
        idx = np.searchsorted(freqs, edges)
        idx = np.clip(idx, 1, len(freqs) - 1)
        self._bins = [(int(idx[i]), max(int(idx[i]) + 1, int(idx[i + 1]))) for i in range(n_bars)]
        self._prev_mag: np.ndarray | None = None
        self._agc = 1e-3  # running loudness for auto gain

        def band(lo: float, hi_: float) -> np.ndarray:
            return (freqs >= lo) & (freqs < hi_)

        self._band_idx = [band(20, 250), band(250, 2000), band(2000, 8000)]
        nyq = samplerate / 2
        self._centroid_scale = 1.0 / nyq

    def process(self, block: np.ndarray) -> AudioFeatures:
        block = np.asarray(block, dtype=np.float32)
        if block.size != self.blocksize:
            fixed = np.zeros(self.blocksize, np.float32)
            n = min(block.size, self.blocksize)
            fixed[:n] = block[:n]
            block = fixed

        rms = float(np.sqrt(np.mean(block * block)))
        self._agc = max(rms, self._agc * 0.9995, 1e-4)
        gain = min(4.0, 0.45 / self._agc)

        mag = np.abs(np.fft.rfft(block * self._hann))
        mag = np.log1p(mag * 40.0)

        spectrum = np.empty(self.n_bars, np.float32)
        for i, (a, b) in enumerate(self._bins):
            spectrum[i] = mag[a:b].mean() if b > a else mag[a]
        spectrum /= max(float(spectrum.max()), 1e-6)

        bands = np.array(
            [float(mag[m].mean()) if m.any() else 0.0 for m in self._band_idx], np.float32
        )
        bmax = float(bands.max())
        if bmax > 1e-6:
            bands /= bmax

        # spectral flux (novelty)
        if self._prev_mag is not None and self._prev_mag.shape == mag.shape:
            flux = float(np.sum(np.clip(mag - self._prev_mag, 0, None)))
        else:
            flux = 0.0
        self._prev_mag = mag

        total = float(mag.sum()) + 1e-6
        centroid = float((self._freqs * mag).sum() / total) * self._centroid_scale

        # waveform downsample
        w = block
        if w.size >= 256:
            waveform = w[:: w.size // 256][:256]
        else:
            waveform = np.pad(w, (0, 256 - w.size))
        wmax = float(np.abs(waveform).max())
        if wmax > 1e-6:
            waveform = waveform / wmax

        return AudioFeatures(
            rms=min(1.0, rms * gain),
            bands=bands,
            spectrum=spectrum,
            waveform=waveform.astype(np.float32),
            centroid=min(1.0, centroid * 8.0),  # perceptual stretch
            flux=flux,
        )
