"""Adaptive onset / beat detection from spectral flux."""

from __future__ import annotations

from collections import deque

import numpy as np

from .features import AudioFeatures


class BeatDetector:
    """Threshold on spectral flux over a moving median, refractory-gated.

    Deliberately simple: an auto-VJ wants *responsive* pulses, not a perfect
    BPM clock. ``bpm`` is a running median inter-onset estimate for display
    and scene cadence.
    """

    def __init__(self, blocksize: int = 1024, samplerate: int = 44100,
                 window: int = 64, min_interval: float = 0.24):
        self._dt = blocksize / samplerate
        self._history: deque[float] = deque(maxlen=window)
        self._min_interval = min_interval
        self._last_beat_t = -1.0
        self._iois: deque[float] = deque(maxlen=12)
        self.bpm = 0.0
        self.strong = 0.0  # onset strength above threshold, normalized

    def process(self, f: AudioFeatures) -> bool:
        flux = f.flux
        self._history.append(flux)
        if len(self._history) < 12:
            return False
        arr = np.fromiter(self._history, np.float64)
        med = float(np.median(arr))
        spread = float(np.mean(arr - med)) + 1e-6
        ratio = (flux - med) / spread
        t = f.time
        if ratio > 2.2 and flux > 0.75 * float(arr.max()) and (t - self._last_beat_t) >= self._min_interval:
            if self._last_beat_t > 0:
                ioi = t - self._last_beat_t
                if 0.25 <= ioi <= 2.0:
                    self._iois.append(ioi)
                    if len(self._iois) >= 4:
                        self.bpm = 60.0 / float(np.median(self._iois))
            self._last_beat_t = t
            self.strong = min(1.0, ratio / 6.0)
            return True
        return False
