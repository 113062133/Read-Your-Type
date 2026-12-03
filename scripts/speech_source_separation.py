"""Remove ClearVoice-estimated speech while preserving keyboard audio."""

from functools import lru_cache
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
from scipy import signal

_clearvoice_lock = Lock()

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
def _load_clearvoice():
    try:
        from clearvoice import ClearVoice
    except ImportError as exc:
        raise ImportError(
            "Speech removal requires the source-separation environment. "
            "Install requirements-source-separation.txt in a virtual environment."
        ) from exc
    voice = ClearVoice(
        task="speech_enhancement",
        model_names=["MossFormer2_SE_48K"],
    )
    checkpoint_dir = Path(voice.models[0].args.checkpoint_dir)
    pointer = checkpoint_dir / "last_best_checkpoint"
    name = pointer.read_text().partition("\n")[0].strip() if pointer.is_file() else ""
    if not name or not (checkpoint_dir / name).is_file():
        raise RuntimeError("找不到 MossFormer2 的模型權重，請確認模型下載完成。")
    return voice


def estimate_speech_clearvoice(audio, sr):
    """Extract speech with ClearVoice MossFormer2_SE_48K."""
    import soundfile as sf

    with TemporaryDirectory(prefix="clearvoice-") as temp_dir:
        temp_dir = Path(temp_dir)
        input_path = temp_dir / "mixture.wav"
        output_path = temp_dir / "voice.wav"
        sf.write(input_path, np.asarray(audio, dtype=np.float32), sr)
        # ClearVoice stores the current input and results on the model instance.
        with _clearvoice_lock:
            model = _load_clearvoice()
            result = model(input_path=str(input_path), online_write=False)
            model.write(result, output_path=str(output_path))
        estimated, estimated_sr = sf.read(output_path, always_2d=False)

    if estimated.ndim > 1:
        estimated = np.mean(estimated, axis=1)
    estimated = _resample(estimated, estimated_sr, sr)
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
    if not np.any(np.abs(audio) > 1e-8):
        return audio.copy(), {
            "speech_detected": False,
            "speech_ratio": 0.0,
        }

    # ClearVoice analyzes the complete recording. Do not gate it with VAD: VAD
    # was the reason quiet or short speech regions could be missed.
    estimator = speech_estimator or estimate_speech_clearvoice
    estimated_speech = estimator(audio, sr)
    speech_mask = np.ones_like(audio)
    residual = subtract_estimated_speech(
        audio,
        estimated_speech,
        speech_mask,
        strength=subtraction_strength,
    )
    speech_energy = float(np.mean(np.square(estimated_speech)))
    mixture_energy = float(np.mean(np.square(audio))) + 1e-12
    return residual, {
        "speech_detected": speech_energy > mixture_energy * 1e-6,
        "speech_ratio": 1.0,
    }
