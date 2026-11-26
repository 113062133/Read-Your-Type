"""正規化 + 特徵（Mel 頻譜圖給 CNN、MFCC 給 baseline）+ 波形層級的 data augmentation"""
import numpy as np
import librosa
import torch
import config


def max_norm(X):
    """最大振幅正規化：每個片段除以自己的最大絕對值（消除敲擊力道差異）。numpy 或 torch 都可"""
    if isinstance(X, torch.Tensor):
        return X / (X.abs().amax(dim=1, keepdim=True) + 1e-8)
    return X / (np.abs(X).max(axis=1, keepdims=True) + 1e-8)


class MelSpec(torch.nn.Module):
    """torch 版 Mel 頻譜圖（dB），可在 GPU 上對每個 batch 即時計算，訓練時才能做波形 augmentation。
    (B, SEG_LEN) -> (B, N_MELS, T)；每個樣本各自 top_db=80 截斷"""
    def __init__(self):
        super().__init__()
        fb = librosa.filters.mel(sr=config.SR, n_fft=config.N_FFT, n_mels=config.N_MELS)
        self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))
        self.register_buffer("win", torch.hann_window(config.N_FFT))

    def forward(self, x):
        S = torch.stft(x, config.N_FFT, config.HOP, window=self.win, center=True,
                       pad_mode="constant", return_complex=True).abs() ** 2
        db = 10 * torch.log10(torch.clamp(self.fb @ S, min=1e-10))
        return torch.maximum(db, db.amax(dim=(-2, -1), keepdim=True) - 80.0)


_MEL = None


def mel_spec(X, batch=256):
    """numpy (N, SEG_LEN) -> numpy (N, N_MELS, T)；與訓練時用同一個 MelSpec，確保一致"""
    global _MEL
    if _MEL is None:
        _MEL = MelSpec()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(_MEL(torch.as_tensor(np.asarray(X[i:i + batch]), dtype=torch.float32)).numpy())
    return np.concatenate(out).astype(np.float32)


class NoiseAug:
    """把「真實背景噪音」加進波形，模擬小聲 / 吵雜的按鍵。
    噪音庫 = 訓練片段最後 25ms（按鍵與放開聲都已結束的背景），用 Hann 視窗 overlap-add 拼成整段長度。
    SNR 定義為 20*log10(片段峰值 / 噪音 RMS)，從 [snr_lo, snr_hi] dB 均勻抽樣。"""
    def __init__(self, X_train_raw, p=0.5, snr_lo=15.0, snr_hi=35.0, gain_db=6.0, tail=1100):
        self.bank = torch.tensor(np.asarray(X_train_raw)[:, -tail:], dtype=torch.float32)
        self.p, self.lo, self.hi, self.gain_db, self.L = p, snr_lo, snr_hi, gain_db, tail
        self.win = torch.hann_window(tail)

    def make_noise(self, B, n):
        hop = self.L // 2
        k = (n - self.L) // hop + 2
        out = torch.zeros(B, (k - 1) * hop + self.L)
        idx = torch.randint(len(self.bank), (B, k))
        for j in range(k):
            out[:, j * hop:j * hop + self.L] += self.bank[idx[:, j]] * self.win
        out = out[:, :n]
        return out / (out.pow(2).mean(1, keepdim=True).sqrt() + 1e-12)

    def __call__(self, x):
        """x: (B, N) 原始波形（CPU tensor）"""
        B, n = x.shape
        x = x.clone()
        use = torch.rand(B) < self.p
        if use.any():
            snr = torch.empty(int(use.sum())).uniform_(self.lo, self.hi)
            peak = x[use].abs().amax(1)
            noise = self.make_noise(int(use.sum()), n) * (peak / 10 ** (snr / 20))[:, None]
            x[use] = x[use] + noise
        if self.gain_db > 0:   # 隨機音量（--no-norm 時才有作用；有正規化時會被抵銷）
            g = 10 ** (torch.empty(B, 1).uniform_(-self.gain_db, self.gain_db) / 20)
            x = x * g
        return x


def mfcc_stats(X, n_mfcc=20):
    """baseline 用：MFCC + delta 在時間軸上取 mean/std，得到固定長度向量"""
    M = librosa.feature.mfcc(y=X, sr=config.SR, n_mfcc=n_mfcc, n_fft=config.N_FFT, hop_length=config.HOP)
    D = librosa.feature.delta(M)
    F = np.concatenate([M.mean(-1), M.std(-1), D.mean(-1), D.std(-1)], axis=-1)
    return F.astype(np.float32)
