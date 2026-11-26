"""Noise reduction utilities for keystroke recordings.

The reducer estimates a noise spectrum from regions that do not contain a
detected keystroke. It intentionally uses a soft spectral mask: an aggressive
binary mask removes useful keyboard resonances together with the noise.
"""

import numpy as np
from scipy import ndimage, signal


def reduce_stationary_noise(
    audio,
    sr,
    keystroke_peaks,
    protect_ms=100,
    n_fft=1024,
    hop_length=256,
    strength=1.0,
    min_gain=0.12,
):
    """Reduce background noise while protecting detected keystrokes."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1:
        raise ValueError("audio must be a mono waveform")
    if not 0.0 <= min_gain <= 1.0:
        raise ValueError("min_gain must be between 0 and 1")
    if strength < 0.0:
        raise ValueError("strength must be non-negative")

    _, times, spectrum = signal.stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="zeros",
        padded=True,
    )

    noise_frames = np.ones(times.shape, dtype=bool)
    protect_seconds = protect_ms / 1000.0
    for peak in np.asarray(keystroke_peaks, dtype=int):
        peak_time = peak / sr
        noise_frames &= np.abs(times - peak_time) > protect_seconds

    if np.count_nonzero(noise_frames) < 5:
        raise ValueError(
            "not enough background audio to estimate noise; leave longer gaps "
            "before, between, or after keystrokes"
        )

    power = np.abs(spectrum) ** 2
    noise_power = np.median(power[:, noise_frames], axis=1, keepdims=True)

    clean_power = np.maximum(power - strength * noise_power, 0.0)
    gain = clean_power / (power + 1e-12)
    gain = np.sqrt(np.clip(gain, min_gain**2, 1.0))
    gain = ndimage.uniform_filter(gain, size=(3, 3), mode="nearest")

    _, cleaned = signal.istft(
        spectrum * gain,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        input_onesided=True,
        boundary=True,
    )

    if len(cleaned) < len(audio):
        cleaned = np.pad(cleaned, (0, len(audio) - len(cleaned)))
    return cleaned[: len(audio)]
