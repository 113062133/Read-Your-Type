"""Dedicated unfrozen binary Key vs Non-Key CNN Gate with pre-normalization physical features."""

from pathlib import Path

import numpy as np

import config

try:  # torch is optional so the API can boot (and CI can test) without model dependencies
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised in torch-free CI
    torch = None
    nn = None

SR = config.SR
CLIP = config.SEG_LEN
PRE_SAMPLES = int(0.025 * SR)  # 1102 samples (25 ms)
AUX_DIM = 8


def extract_gate_aux_features(clips: np.ndarray) -> np.ndarray:
    """Extract 8 physical/acoustic scalar features BEFORE `max_norm`.

    Columns (all in dB for smooth neural scaling):
      0: clip_rms_db        — overall 150 ms RMS energy (dBFS)
      1: peak_db            — peak amplitude around onset [20..35 ms] (dBFS)
      2: local_snr_db       — onset RMS [22..37 ms] minus pre-onset background RMS [0..17 ms]
      3: crest_db           — onset peak minus overall clip RMS (impulse sharpness)
      4: hi_lo_ratio_db     — >2 kHz / <1 kHz onset spectral energy ratio (dB)
      5: vhi_mid_ratio_db   — >4 kHz / 1–2 kHz onset spectral energy ratio (dB)
      6: attack_decay_db    — onset RMS [22..37 ms] minus early tail RMS [45..85 ms]
      7: late_tail_snr_db   — onset RMS [22..37 ms] minus late tail RMS [95..145 ms]
    """
    X = np.asarray(clips, dtype=np.float32).reshape(-1, CLIP)
    if len(X) == 0:
        return np.empty((0, AUX_DIM), dtype=np.float32)

    eps = 1e-12
    pre_seg = X[:, : int(0.017 * SR)]  # 0..17 ms (before press)
    onset_seg = X[:, int(0.022 * SR) : int(0.037 * SR)]  # 22..37 ms (15 ms press window)
    early_tail = X[:, int(0.045 * SR) : int(0.085 * SR)]  # 45..85 ms
    late_tail = X[:, int(0.095 * SR) : int(0.145 * SR)]  # 95..145 ms

    clip_rms = np.sqrt(np.mean(np.square(X, dtype=np.float64), axis=1) + eps)
    pre_rms = np.sqrt(np.mean(np.square(pre_seg, dtype=np.float64), axis=1) + eps)
    onset_rms = np.sqrt(np.mean(np.square(onset_seg, dtype=np.float64), axis=1) + eps)
    early_rms = np.sqrt(np.mean(np.square(early_tail, dtype=np.float64), axis=1) + eps)
    late_rms = np.sqrt(np.mean(np.square(late_tail, dtype=np.float64), axis=1) + eps)
    onset_peak = np.max(np.abs(X[:, int(0.018 * SR) : int(0.038 * SR)]), axis=1) + 1e-8

    clip_rms_db = 20.0 * np.log10(clip_rms)
    peak_db = 20.0 * np.log10(onset_peak)
    local_snr_db = 20.0 * np.log10(onset_rms / np.maximum(pre_rms, 1e-6))
    crest_db = peak_db - clip_rms_db
    attack_decay_db = 20.0 * np.log10(onset_rms / np.maximum(early_rms, 1e-6))
    late_tail_snr_db = 20.0 * np.log10(onset_rms / np.maximum(late_rms, 1e-6))

    # Spectral band ratios in the 25 ms window around the onset [18..43 ms] (1102 samples)
    spec_seg = X[:, int(0.018 * SR) : int(0.043 * SR)].astype(np.float64)
    win = np.hanning(spec_seg.shape[1])[None, :]
    power = np.abs(np.fft.rfft(spec_seg * win, n=1024, axis=1)) ** 2
    freqs = np.fft.rfftfreq(1024, d=1.0 / SR)

    lo_band = np.mean(power[:, (freqs >= 250.0) & (freqs < 1000.0)], axis=1) + eps
    mid_band = np.mean(power[:, (freqs >= 1000.0) & (freqs < 2000.0)], axis=1) + eps
    hi_band = np.mean(power[:, freqs >= 2000.0], axis=1) + eps
    vhi_band = np.mean(power[:, freqs >= 4000.0], axis=1) + eps

    hi_lo_ratio_db = 10.0 * np.log10(hi_band / lo_band)
    vhi_mid_ratio_db = 10.0 * np.log10(vhi_band / mid_band)

    out = np.column_stack(
        (
            clip_rms_db,
            peak_db,
            local_snr_db,
            crest_db,
            hi_lo_ratio_db,
            vhi_mid_ratio_db,
            attack_decay_db,
            late_tail_snr_db,
        )
    )
    return np.clip(out, -120.0, 120.0).astype(np.float32)


class KeyGateNet(nn.Module if nn is not None else object):
    """Unfrozen 4-block 2D CNN on 64x64 Log-Mel + auxiliary pre-norm acoustic features."""

    def __init__(self, aux_dim: int = AUX_DIM, dropout: float = 0.25):
        super().__init__()

        def blk(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        # Keep both global avg AND max pooling across time-frequency so sharp transient strikes stand out.
        self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128), blk(128, 256))
        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 + 32, 64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, mel, aux):
        feat_map = self.f(mel)
        emb = 0.5 * (feat_map.mean(dim=(-2, -1)) + feat_map.amax(dim=(-2, -1)))
        aux_emb = self.aux_mlp(aux)
        return self.head(torch.cat((emb, aux_emb), dim=1)).squeeze(1)


class KeyGate:
    """Runtime inference wrapper for the binary Key vs Non-Key CNN Gate."""

    def __init__(self, ckpt_path, device=None):
        if torch is None:
            raise ImportError("KeyGate requires PyTorch; install model/requirements.txt")
        self.ckpt_path = str(Path(ckpt_path))
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        if int(ck.get("version", 0)) != 1:
            raise ValueError(f"Unsupported KeyGate checkpoint version: {ck.get('version')}")
        aux_dim = int(ck.get("aux_dim", AUX_DIM))
        if aux_dim != AUX_DIM:
            raise ValueError(f"Unexpected KeyGate aux_dim {aux_dim} != {AUX_DIM}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mel_mu = float(ck["mel_mu"])
        self.mel_sd = float(ck["mel_sd"])
        self.aux_mu = np.asarray(ck["aux_mu"], dtype=np.float32)
        self.aux_sd = np.maximum(np.asarray(ck["aux_sd"], dtype=np.float32), 1e-5)
        self.threshold = float(ck.get("threshold", 0.5))
        self.strong_threshold = float(ck.get("strong_threshold", self.threshold))

        self.model = KeyGateNet(aux_dim=aux_dim)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()

    def predict_proba(self, clips: np.ndarray, batch_size: int = 128) -> np.ndarray:
        X = np.asarray(clips, dtype=np.float32).reshape(-1, CLIP)
        if len(X) == 0:
            return np.empty(0, dtype=np.float32)

        import features

        aux = (extract_gate_aux_features(X) - self.aux_mu) / self.aux_sd
        mel = (features.mel_spec(features.max_norm(X)) - self.mel_mu) / self.mel_sd

        probs = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                m_b = torch.from_numpy(mel[start : start + batch_size, None]).float().to(self.device)
                a_b = torch.from_numpy(aux[start : start + batch_size]).float().to(self.device)
                logits = self.model(m_b, a_b)
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs).astype(np.float32)

    def accept_mask(self, clips: np.ndarray, *, is_strong: np.ndarray = None) -> np.ndarray:
        probs = self.predict_proba(clips)
        if is_strong is None:
            return probs >= self.threshold
        strong_mask = np.asarray(is_strong, dtype=bool)
        cutoffs = np.where(strong_mask, self.strong_threshold, self.threshold)
        return probs >= cutoffs
