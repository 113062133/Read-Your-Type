"""Score quiet transients that the primary keystroke detector may miss."""

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal, special

from scripts.keystroke_audio import rms_envelope


BANDS = ((250, 600), (600, 1500), (1500, 3500), (3500, 9500))
OFFSETS_MS = (-50, -28, -15, -7, -3, 0, 3, 7, 14, 25, 42, 70)
FEATURE_COUNT = (len(BANDS) + 1) * (len(OFFSETS_MS) + 2)


def candidate_features(audio, sr, envelope):
    """Return possible transients and their short-term band energy profiles."""
    hop = max(1, round(sr * 0.002))
    frame_samples = np.arange(0, len(envelope), hop)
    frame_levels = ndimage.maximum_filter1d(envelope, hop, mode="nearest")[frame_samples]
    floor = ndimage.median_filter(frame_levels, size=401, mode="nearest")
    snr = envelope / np.maximum(np.interp(np.arange(len(envelope)), frame_samples, floor), 0.00002)
    peaks = signal.find_peaks(snr, height=1.55, prominence=0.65, distance=round(sr * 0.009))[0]
    if not len(peaks):
        return peaks, np.empty((0, FEATURE_COUNT), dtype=np.float32)

    offsets = np.rint(np.asarray(OFFSETS_MS) * sr / 1000).astype(int)
    positions = np.clip(peaks[:, None] + offsets, 0, len(audio) - 1)

    def band_profile(levels):
        frames = ndimage.maximum_filter1d(levels, hop, mode="nearest")[frame_samples]
        background = ndimage.median_filter(frames, size=401, mode="nearest")
        width = max(1, round(sr * 0.003))
        around = ndimage.maximum_filter1d(levels, width, mode="nearest")
        signal_level = np.log(np.maximum(around[positions], 0.000001))
        peak_level = np.log(np.maximum(around[peaks], 0.000001))
        local_level = np.log(np.maximum(np.interp(peaks, frame_samples, background), 0.000001))
        return np.column_stack((signal_level - peak_level[:, None], peak_level, peak_level - local_level))

    profiles = [band_profile(envelope)]
    for low, high in BANDS:
        band_filter = signal.butter(3, (low, high), "bandpass", fs=sr, output="sos")
        band = signal.sosfiltfilt(band_filter, audio)
        profiles.append(band_profile(rms_envelope(band, max(1, round(sr * 0.0025)))))
    return peaks, np.concatenate(profiles, axis=1).astype(np.float32)


@dataclass(frozen=True)
class WeakOnsetDetector:
    mean: np.ndarray
    scale: np.ndarray
    hidden_weights: np.ndarray
    hidden_bias: np.ndarray
    output_weights: np.ndarray
    output_bias: float
    threshold: float
    minimum_interval_ms: int
    key_threshold: float = 0.0

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["version"]) != 1:
                raise ValueError("Unsupported weak onset model version")
            mean, scale = saved["mean"], saved["scale"]
            hidden_weights, hidden_bias = saved["hidden_weights"], saved["hidden_bias"]
            output_weights = saved["output_weights"]
            output_bias, threshold = float(saved["output_bias"]), float(saved["threshold"])
            minimum_interval_ms = int(saved["minimum_interval_ms"])
            key_threshold = float(saved["key_threshold"])
        if (mean.shape != (FEATURE_COUNT,) or scale.shape != mean.shape
                or hidden_bias.ndim != 1 or not len(hidden_bias)
                or hidden_weights.shape != (FEATURE_COUNT, len(hidden_bias))
                or output_weights.shape != hidden_bias.shape or np.any(scale <= 0)
                or not all(np.isfinite(p).all() for p in
                           (mean, scale, hidden_weights, hidden_bias, output_weights, output_bias))
                or not 0 < threshold < 1 or not 0 <= key_threshold < 1
                or not 0 < minimum_interval_ms <= 180):
            raise ValueError("Invalid weak onset model")
        return cls(mean, scale, hidden_weights, hidden_bias, output_weights, output_bias, threshold,
                   minimum_interval_ms, key_threshold)

    def predict(self, features):
        hidden = np.tanh(((features - self.mean) / self.scale) @ self.hidden_weights + self.hidden_bias)
        return special.expit(hidden @ self.output_weights + self.output_bias)

    def select(self, peaks, scores, strong_peaks, sr):
        """Give each existing strong peak priority over any new candidates."""
        distance = round(sr * self.minimum_interval_ms / 1000)
        keep = sorted(strong_peaks)
        added = []
        eligible = np.flatnonzero(scores >= self.threshold)
        for i in eligible[np.argsort(-scores[eligible], kind="stable")]:
            peak = peaks[i]
            pos = bisect_left(keep, peak)
            if pos and peak - keep[pos - 1] < distance:
                continue
            if pos < len(keep) and keep[pos] - peak < distance:
                continue
            added.append(peak)
            keep.insert(pos, peak)
        return np.asarray(sorted(added), dtype=np.int64)

    def candidates(self, audio, sr, envelope):
        peaks, features = candidate_features(audio, sr, envelope)
        scores = self.predict(features)
        eligible = scores >= self.threshold
        return peaks[eligible], scores[eligible]
