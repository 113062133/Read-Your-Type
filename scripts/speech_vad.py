"""Speech activity detection helpers for keystroke recordings."""

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy import signal

try:
    import webrtcvad
except ImportError:  # pragma: no cover - depends on the local environment
    webrtcvad = None


VAD_SAMPLE_RATE = 16000
FRAME_MS = 30


@dataclass(frozen=True)
class VadFrame:
    start_s: float
    end_s: float
    is_speech: bool


def _to_vad_pcm(audio, sr):
    """Convert a mono float waveform to 16 kHz signed 16-bit PCM."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1:
        raise ValueError("audio must be mono")

    common = gcd(int(sr), VAD_SAMPLE_RATE)
    resampled = signal.resample_poly(
        audio,
        VAD_SAMPLE_RATE // common,
        int(sr) // common,
    )
    peak = np.max(np.abs(resampled)) if len(resampled) else 0.0
    if peak > 1.0:
        resampled = resampled / peak
    pcm = (np.clip(resampled, -1.0, 1.0) * 32767).astype("<i2")
    return pcm


def detect_speech_frames(audio, sr, aggressiveness=3):
    """Return WebRTC VAD decisions for consecutive 30 ms frames."""
    if webrtcvad is None:
        raise ImportError(
            "Speech filtering requires 'webrtcvad-wheels'. Install it with: "
            "python -m pip install webrtcvad-wheels"
        )
    if aggressiveness not in (0, 1, 2, 3):
        raise ValueError("aggressiveness must be 0, 1, 2, or 3")

    pcm = _to_vad_pcm(audio, sr)
    frame_samples = VAD_SAMPLE_RATE * FRAME_MS // 1000
    vad = webrtcvad.Vad(aggressiveness)
    frames = []

    for start in range(0, len(pcm) - frame_samples + 1, frame_samples):
        end = start + frame_samples
        frames.append(
            VadFrame(
                start_s=start / VAD_SAMPLE_RATE,
                end_s=end / VAD_SAMPLE_RATE,
                is_speech=vad.is_speech(pcm[start:end].tobytes(), VAD_SAMPLE_RATE),
            )
        )
    return frames


def speech_near_keystroke(
    frames,
    peak_time_s,
    context_before_ms=180,
    context_after_ms=220,
    protect_before_ms=35,
    protect_after_ms=75,
    min_consecutive_frames=3,
):
    """Detect sustained speech near a key while ignoring its transient.

    WebRTC VAD can classify a broadband keyboard click as speech. We therefore
    ignore frame centres close to the detected key and require several
    consecutive voiced frames in the surrounding context.
    """
    context_start = peak_time_s - context_before_ms / 1000.0
    context_end = peak_time_s + context_after_ms / 1000.0
    protected_start = peak_time_s - protect_before_ms / 1000.0
    protected_end = peak_time_s + protect_after_ms / 1000.0

    longest_run = 0
    current_run = 0
    for frame in frames:
        centre = (frame.start_s + frame.end_s) / 2.0
        in_context = context_start <= centre <= context_end
        protected = protected_start <= centre <= protected_end
        if in_context and not protected and frame.is_speech:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0

    return longest_run >= min_consecutive_frames
