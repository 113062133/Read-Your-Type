"""Text-queried target sound extraction using AudioSep (CLAP + ResUNet30)."""

from functools import lru_cache
from math import gcd
import os
from pathlib import Path
from threading import Lock
from typing import Callable

import numpy as np
from scipy import signal

AUDIOSEP_SR = 32000
DEFAULT_KEYBOARD_PROMPT = "keyboard typing"
HF_REPO_ID = "nielsr/audiosep-demo"
HF_WEIGHTS_NAME = "pytorch_model.bin"
MIN_STFT_SAMPLES = 2049
TARGET_AUDIOSEP_RMS = 0.06
MAX_AUDIOSEP_GAIN = 50.0

_audiosep_lock = Lock()
ROOT = Path(__file__).resolve().parents[1]


def _resample(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if int(source_sr) == int(target_sr):
        return np.asarray(audio, dtype=np.float32)
    common = gcd(int(source_sr), int(target_sr))
    return signal.resample_poly(
        np.asarray(audio, dtype=np.float64),
        int(target_sr) // common,
        int(source_sr) // common,
    ).astype(np.float32)


def chunked_separate(
    mixture: np.ndarray,
    run_chunk: Callable[[np.ndarray], np.ndarray],
    *,
    sr: int = AUDIOSEP_SR,
    center_sec: float = 4.0,
    context_sec: float = 1.0,
) -> np.ndarray:
    """Run separation in constant-size overlapping context windows without dropping short clips."""
    wave = np.asarray(mixture, dtype=np.float32).ravel()
    total = len(wave)
    if total == 0:
        return wave.copy()

    center = max(1, round(center_sec * sr))
    context = max(0, round(context_sec * sr))
    window = center + 2 * context
    if total <= window:
        out = np.asarray(run_chunk(wave), dtype=np.float32).ravel()
        if len(out) < total:
            out = np.pad(out, (0, total - len(out)))
        return out[:total]

    out = np.zeros(total, dtype=np.float32)
    fade = min(round(0.05 * sr), context)
    fade_weights = np.linspace(0.0, 1.0, fade, dtype=np.float32) if fade > 0 else None

    for pos in range(0, total, center):
        end = min(total, pos + center)
        win_start = max(0, min(pos - context, total - window))
        chunk_out = np.asarray(run_chunk(wave[win_start : win_start + window]), dtype=np.float32).ravel()
        out[pos:end] = chunk_out[pos - win_start : end - win_start]
        if pos > 0 and fade > 0:
            prev_slice = slice(pos - fade, pos)
            curr_slice = slice(pos - fade - win_start, pos - win_start)
            out[prev_slice] = (1.0 - fade_weights) * out[prev_slice] + fade_weights * chunk_out[curr_slice]

    return out


def _resolve_checkpoint_path() -> Path:
    configured = os.environ.get("AUDIOSEP_CHECKPOINT")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f"找不到指定的 AudioSep 權重：{path}")
        return path

    candidates = [
        ROOT / "making_data" / "checkpoints" / "AudioSep" / HF_WEIGHTS_NAME,
        Path.cwd() / "checkpoints" / "AudioSep" / HF_WEIGHTS_NAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "AudioSep 需要安裝 huggingface_hub、transformers 與 torchlibrosa。"
        ) from exc

    target_dir = ROOT / "making_data" / "checkpoints" / "AudioSep"
    target_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=HF_WEIGHTS_NAME, local_dir=str(target_dir)))


@lru_cache(maxsize=1)
def _load_audiosep():
    try:
        import torch
        from torch import nn
        import torch.nn.functional as F
        from transformers import RobertaConfig, RobertaModel, RobertaTokenizer
        try:
            from scripts._audiosep_resunet import ResUNet30
        except ImportError:
            from _audiosep_resunet import ResUNet30
    except ImportError as exc:
        raise ImportError(
            "AudioSep 需要 source-separation 環境（請在 .venv-separation 安裝 requirements-source-separation.txt）。"
        ) from exc

    class ClapTextQueryEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            config = RobertaConfig.from_pretrained("roberta-base")
            self.text_branch = RobertaModel(config)
            self.text_projection = nn.Sequential(
                nn.Linear(768, 512),
                nn.ReLU(),
                nn.Linear(512, 512),
            )

        def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            pooled = self.text_branch(input_ids=input_ids, attention_mask=attention_mask)["pooler_output"]
            projected = self.text_projection(pooled)
            return F.normalize(projected, dim=-1).float()

    ckpt_path = _resolve_checkpoint_path()
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    text_encoder = ClapTextQueryEncoder()
    text_prefix = "query_encoder.model."
    text_state = {
        k[len(text_prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(text_prefix)
        and (k[len(text_prefix):].startswith("text_branch.") or k[len(text_prefix):].startswith("text_projection."))
        and not k.endswith("position_ids")
    }
    missing_t, unexpected_t = text_encoder.load_state_dict(text_state, strict=True)
    if missing_t or unexpected_t:
        raise RuntimeError(f"AudioSep CLAP 文字編碼器權重不完整：{missing_t} / {unexpected_t}")
    text_encoder.eval()

    ss_model = ResUNet30(input_channels=1, output_channels=1, condition_size=512)
    ss_prefix = "ss_model."
    ss_state = {k[len(ss_prefix):]: v for k, v in state_dict.items() if k.startswith(ss_prefix)}
    ss_model.load_state_dict(ss_state, strict=True)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    ss_model.to(device).eval()
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    del state_dict
    return torch, tokenizer, text_encoder, ss_model, device


@lru_cache(maxsize=32)
def _encode_prompt(prompt: str):
    torch, tokenizer, text_encoder, _, device = _load_audiosep()
    tokens = tokenizer(
        [prompt],
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        cond = text_encoder.encode(tokens["input_ids"], tokens["attention_mask"])
    return cond.to(device)


def with_audiosep_gain(
    wave_32k: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    target_rms: float = TARGET_AUDIOSEP_RMS,
    max_gain: float = MAX_AUDIOSEP_GAIN,
) -> np.ndarray:
    """Match ResUNet30 BatchNorm0 input scale on quiet recordings, then restore physical gain."""
    x = np.asarray(wave_32k, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    if rms <= 1e-9:
        return np.zeros_like(x)
    gain = min(max_gain, target_rms / rms) if rms < target_rms else (target_rms / rms)
    out = np.asarray(fn(x * gain), dtype=np.float32)
    return (out / gain).astype(np.float32)


def separate_audiosep_32k(audio_32k: np.ndarray, prompt: str = DEFAULT_KEYBOARD_PROMPT) -> np.ndarray:
    """Separate a 32 kHz mono waveform matching a natural-language text query."""
    with _audiosep_lock:
        torch, _, _, ss_model, device = _load_audiosep()
        condition = _encode_prompt(prompt)

        def run_chunk(chunk: np.ndarray) -> np.ndarray:
            length = len(chunk)
            padded = np.pad(chunk, (0, MIN_STFT_SAMPLES - length)) if length < MIN_STFT_SAMPLES else chunk
            with torch.no_grad():
                tensor = torch.as_tensor(padded, dtype=torch.float32, device=device)[None, None, :]
                out = ss_model({"mixture": tensor, "condition": condition})["waveform"]
                wav = out.squeeze(0).squeeze(0).detach().cpu().numpy()
            return wav[:length]

        return with_audiosep_gain(
            audio_32k,
            lambda scaled: chunked_separate(scaled, run_chunk, sr=AUDIOSEP_SR, center_sec=4.0, context_sec=1.0),
        )


def extract_target_audio(
    audio: np.ndarray,
    sr: int,
    prompt: str = DEFAULT_KEYBOARD_PROMPT,
    *,
    separator: Callable[[np.ndarray, str], np.ndarray] = None,
):
    """Extract target sound (e.g. keyboard typing) and return a sample-aligned waveform at `sr`."""
    query = (prompt or "").strip()
    if not query:
        raise ValueError("AudioSep 文字提示不可為空白。")
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim != 1:
        raise ValueError("audio must be 1D mono")
    if not len(mono) or not np.any(np.abs(mono) > 1e-8):
        return np.zeros_like(mono, dtype=np.float32), {
            "prompt": query,
            "target_detected": False,
            "energy_ratio": 0.0,
        }

    audio_32k = _resample(mono, sr, AUDIOSEP_SR)
    fn = separator or separate_audiosep_32k
    separated_32k = np.asarray(fn(audio_32k, query), dtype=np.float32).ravel()
    restored = _resample(separated_32k, AUDIOSEP_SR, sr)
    if len(restored) < len(mono):
        restored = np.pad(restored, (0, len(mono) - len(restored)))
    restored = np.clip(restored[: len(mono)], -1.0, 1.0).astype(np.float32)

    target_energy = float(np.mean(np.square(restored, dtype=np.float64)))
    mixture_energy = float(np.mean(np.square(mono, dtype=np.float64))) + 1e-12
    ratio = target_energy / mixture_energy
    return restored, {
        "prompt": query,
        "target_detected": target_energy > mixture_energy * 1e-6,
        "energy_ratio": round(ratio, 6),
    }
