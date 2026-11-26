"""Remove estimated speech while preserving non-speech residual audio."""

from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
from scipy import signal

from speech_vad import detect_speech_frames


def build_speech_mask(frames, num_samples, sr, fade_ms=45):
    """Create a smooth sample-level mask from WebRTC VAD decisions."""
    mask = np.zeros(num_samples, dtype=np.float64)
    for frame in frames:
        if not frame.is_speech:
            continue
        start = max(0, int(frame.start_s * sr))
        end = min(num_samples, int(frame.end_s * sr))
        mask[start:end] = 1.0

    fade_samples = max(1, int(sr * fade_ms / 1000.0))
    kernel = np.hanning(2 * fade_samples + 1)
    kernel /= np.sum(kernel)
    return np.clip(np.convolve(mask, kernel, mode="same"), 0.0, 1.0)


def subtract_estimated_speech(mixture, estimated_speech, speech_mask, strength=1.0):
    """Subtract a speech estimate only where VAD reports speech."""
    mixture = np.asarray(mixture, dtype=np.float64)
    estimated_speech = np.asarray(estimated_speech, dtype=np.float64)
    speech_mask = np.asarray(speech_mask, dtype=np.float64)
    if mixture.shape != estimated_speech.shape or mixture.shape != speech_mask.shape:
        raise ValueError("mixture, estimated_speech, and speech_mask must have equal shapes")
    if not 0.0 <= strength <= 1.5:
        raise ValueError("strength must be between 0.0 and 1.5")
    return mixture - strength * speech_mask * estimated_speech


def _resample(audio, source_sr, target_sr):
    if source_sr == target_sr:
        return np.asarray(audio, dtype=np.float64)
    common = gcd(int(source_sr), int(target_sr))
    return signal.resample_poly(audio, target_sr // common, source_sr // common)


@lru_cache(maxsize=1)
def _load_sepformer():
    try:
        import torch
        from speechbrain.inference.separation import SepformerSeparation
        from speechbrain.utils.fetching import LocalStrategy
    except ImportError as exc:
        raise ImportError(
            "Speech removal requires the source-separation environment. "
            "Install requirements-source-separation.txt in a virtual environment."
        ) from exc

    model_dir = Path(__file__).resolve().parents[1] / ".model-cache" / "sepformer-whamr"
    model = SepformerSeparation.from_hparams(
        source="speechbrain/sepformer-whamr-enhancement",
        savedir=str(model_dir),
        local_strategy=LocalStrategy.COPY,
    )
    return torch, model


def estimate_speech_sepformer(audio, sr):
    """Estimate speech with SpeechBrain's pretrained WHAMR SepFormer."""
    torch, model = _load_sepformer()
    model_sr = int(getattr(model.hparams, "sample_rate", 8000))
    model_audio = _resample(audio, sr, model_sr)
    tensor = torch.from_numpy(model_audio.astype(np.float32)).unsqueeze(0)

    with torch.no_grad():
        estimated = model.separate_batch(tensor)

    estimated = estimated.detach().cpu().numpy().squeeze()
    estimated = _resample(estimated, model_sr, sr)
    if len(estimated) < len(audio):
        estimated = np.pad(estimated, (0, len(audio) - len(estimated)))
    return estimated[: len(audio)]


def remove_speech(
    audio,
    sr,
    vad_aggressiveness=3,
    subtraction_strength=1.0,
    speech_estimator=None,
):
    """Return non-speech residual and diagnostics for a mono waveform."""
    audio = np.asarray(audio, dtype=np.float64)
    frames = detect_speech_frames(audio, sr, aggressiveness=vad_aggressiveness)
    mask = build_speech_mask(frames, len(audio), sr)

    if not np.any(mask > 0.01):
        return audio.copy(), {
            "speech_detected": False,
            "speech_ratio": 0.0,
        }

    estimator = speech_estimator or estimate_speech_sepformer
    estimated_speech = estimator(audio, sr)
    residual = subtract_estimated_speech(
        audio,
        estimated_speech,
        mask,
        strength=subtraction_strength,
    )
    return residual, {
        "speech_detected": True,
        "speech_ratio": float(np.mean(mask)),
    }
