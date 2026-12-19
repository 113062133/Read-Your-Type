"""即時按鍵辨識的核心：串流按鍵偵測（KeystrokeDetector）+ 模型（KeyClassifier）

api_server.py 和本機測試都用這個檔案。流程：
  連續音訊 → 偵測高頻瞬態 → 切出峰值位於 25 ms 的 150 ms 片段 → CNN 預測

可接受任何取樣率：偵測在原始取樣率上做，切出的片段再轉成 44.1 kHz 給模型。
"""
import sys
import time
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt, resample_poly

import config

sys.path.append(str(Path(__file__).resolve().parents[1]))
from scripts.audio_cleaning import reduce_background_sliding

MODEL_SR = config.SR                 # 44100
CLIP = config.SEG_LEN                # 6615 = 0.15 s
HP_HZ = 1000                         # 只看 1 kHz 以上（和 keyrec.py 切割訓練資料時相同）
RECORDING_PRE_SAMPLES = int(0.025 * MODEL_SR)
STREAM_HP_HZ = 600
STREAM_RMS_WINDOW = 0.0025
STREAM_MIN_ENERGY = 0.00020 ** 2


def hp_envelope(x, sr, *, cutoff=HP_HZ, window=0.005):
    """非因果高通及平滑能量包絡。"""
    sos = butter(4, cutoff, "hp", fs=sr, output="sos")
    h = sosfiltfilt(sos, np.asarray(x, dtype=np.float64))
    w = max(1, int(window * sr))
    return np.convolve(h ** 2, np.ones(w) / w, mode="same")


def to_model_sr(x, sr):
    if sr == MODEL_SR:
        return np.asarray(x, dtype=np.float32)
    g = gcd(int(sr), MODEL_SR)
    return resample_poly(np.asarray(x, dtype=np.float64), MODEL_SR // g, int(sr) // g).astype(np.float32)


@dataclass
class Keystroke:
    t: float                      # 按鍵在串流中的時間（秒，從串流開始算）
    clip: np.ndarray              # 0.15 s、44.1 kHz、峰值在 0.025 s 的片段
    snr_db: float


class KeystrokeDetector:
    """串流按鍵偵測器。feed() 一次給一小段音訊（float32，-1~1），回傳這段時間內偵測完成的按鍵。

    - 觸發：高通能量超過背景（最近幾秒能量的中位數）thresh_db 以上
    - 不應期 refractory 秒：避免同一下按鍵的「放開聲」被當成第二下
    - 觸發後等到聲音收齊（0.2 s）才切片段，所以每個按鍵約有 0.2 s 的延遲
    """

    def __init__(self, sr, thresh_db=15.0, refractory=0.18, floor_sec=3.0, *, clean_background=False):
        self.sr = int(sr)
        self.thresh = 10 ** (thresh_db / 10)
        self.refractory = int(refractory * self.sr)
        self.clean_background = bool(clean_background)
        self.sos = butter(4, STREAM_HP_HZ, "hp", fs=self.sr, output="sos")
        self.clip_sos = butter(4, 250, "hp", fs=MODEL_SR, output="sos")
        self.upper_sos = butter(4, 2000, "hp", fs=MODEL_SR, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0
        self.win = max(1, int(STREAM_RMS_WINDOW * self.sr))
        self.buf = np.zeros(0, dtype=np.float32)        # 原始音訊（保留最近幾秒）
        self.env_hist = np.zeros(0, dtype=np.float64)   # 包絡歷史，用來估背景
        self.buf_start = 0                              # buf[0] 對應的串流樣本編號
        self.n_total = 0
        self.last_trigger = -10 ** 12
        self.pending = []                               # 已觸發、等資料收齊的樣本編號
        self.tail = np.zeros(self.win - 1)              # 平滑用的前一段尾巴
        self.floor_n = int(floor_sec * self.sr)
        self.keep = int(max(floor_sec, 1.0) * self.sr)
        self.lookahead = int(0.20 * self.sr)

    def floor(self):
        h = self.env_hist[-self.floor_n:]
        if len(h) < int(0.3 * self.sr):
            return None                                  # 剛開始，背景還沒估好
        return max(float(np.median(h[::16])), STREAM_MIN_ENERGY)

    def feed(self, x):
        x = np.asarray(x, dtype=np.float32).ravel()
        if len(x) == 0:
            return []
        hp, self.zi = sosfilt(self.sos, x.astype(np.float64), zi=self.zi)
        e2 = np.concatenate([self.tail, hp ** 2])
        env = np.convolve(e2, np.ones(self.win) / self.win, mode="valid")
        self.tail = e2[-(self.win - 1):] if self.win > 1 else np.zeros(0)

        fl = self.floor()
        start = self.n_total
        if fl is not None:
            above = np.flatnonzero(env > fl * self.thresh)
            for i in above:
                s = start + int(i)
                if s - self.last_trigger >= self.refractory:
                    self.last_trigger = s
                    self.pending.append(s)

        self.buf = np.concatenate([self.buf, x])
        self.env_hist = np.concatenate([self.env_hist, env])[-self.floor_n:]
        self.n_total += len(x)

        out = []
        while self.pending and self.n_total - self.pending[0] >= self.lookahead:
            s = self.pending.pop(0)
            ks = self._extract(s)
            if ks is not None:
                out.append(ks)

        # 丟掉太舊的音訊（保留足夠給待處理的按鍵）
        oldest_needed = min([self.n_total - self.keep] + [p - int(0.1 * self.sr) for p in self.pending])
        drop = max(0, oldest_needed - self.buf_start)
        if drop > 0:
            self.buf = self.buf[drop:]
            self.buf_start += drop
        return out

    def finish(self):
        """Complete already-triggered candidates without detecting any in the padding."""
        if not self.pending:
            return []
        self.buf = np.pad(self.buf, (0, self.lookahead))
        keys = [self._extract(s) for s in self.pending]
        self.pending.clear()
        return [key for key in keys if key is not None]

    def _extract(self, s):
        sr = self.sr
        a = s - int(0.05 * sr) - self.buf_start
        b = s + self.lookahead - self.buf_start
        if a < 0 or b > len(self.buf):
            return None
        seg_raw = to_model_sr(self.buf[a:b], sr)          # 轉成 44.1 kHz
        if self.clean_background:
            ctx_a = max(0, b - int(1.5 * sr))
            ctx44 = to_model_sr(self.buf[ctx_a:b], sr)
            cleaned_ctx = reduce_background_sliding(ctx44, sr=MODEL_SR)
            seg = cleaned_ctx[-len(seg_raw):] if len(cleaned_ctx) >= len(seg_raw) else reduce_background_sliding(seg_raw, sr=MODEL_SR)
        else:
            seg = seg_raw
        env = hp_envelope(seg, MODEL_SR, cutoff=STREAM_HP_HZ, window=STREAM_RMS_WINDOW)
        o = int(0.05 * MODEL_SR)
        lo, hi = o - int(0.007 * MODEL_SR), o + int(0.055 * MODEL_SR)
        p = lo + int(np.argmax(env[lo:hi]))
        if self.clean_background:
            rms_env = np.sqrt(np.maximum(env, 0.0))
            upper_h = sosfiltfilt(self.upper_sos, np.asarray(seg, dtype=np.float64))
            w_up = max(1, int(0.0025 * MODEL_SR))
            upper_rms = np.sqrt(np.maximum(np.convolve(upper_h ** 2, np.ones(w_up) / w_up, mode="same"), 0.0))
            lvl = rms_env[p]
            around = rms_env[max(0, p - int(0.008 * MODEL_SR)):p + int(0.012 * MODEL_SR)]
            context = rms_env[max(0, p - int(0.085 * MODEL_SR)):max(0, p - int(0.010 * MODEL_SR))]
            if (upper_rms[p] < 0.25 * lvl
                    and np.count_nonzero(around > 0.45 * lvl) >= int(0.009 * MODEL_SR)
                    and len(context) >= int(0.020 * MODEL_SR)
                    and lvl < 3.0 * np.percentile(context, 90)):
                return None
        c0 = p - RECORDING_PRE_SAMPLES
        if c0 < 0 or c0 + CLIP > len(seg):
            return None
        floor44 = max(float(np.median(env)), STREAM_MIN_ENERGY)
        snr = 10 * np.log10(max(env[p], 1e-15) / floor44)
        filtered = sosfiltfilt(self.clip_sos, seg)
        return Keystroke(t=s / sr + (p - o) / MODEL_SR,
                         clip=filtered[c0:c0 + CLIP].astype(np.float32), snr_db=float(snr))


class KeyClassifier:
    """載入 train_cnn.py 存的 best.pt，對 0.15 s 片段做預測"""

    def __init__(self, ckpt_path, device=None):
        import torch
        from test_model import load_model
        self.torch = torch
        self.model, self.ck = load_model(ckpt_path)
        self.labels = list(self.ck["labels"])
        self.ckpt_path = str(ckpt_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.mel = None

    def predict(self, clips, k=3):
        """clips: (N, 6615) float32 → list of dict(key, prob, top)"""
        import features
        X = np.asarray(clips, dtype=np.float32).reshape(-1, CLIP)
        if self.ck["norm"]:
            X = features.max_norm(X)
        S = (features.mel_spec(X) - self.ck["mu"]) / self.ck["sd"]
        with self.torch.no_grad():
            prob = self.model(self.torch.from_numpy(S[:, None]).float().to(self.device)).softmax(1).cpu().numpy()
        res = []
        for p in prob:
            order = np.argsort(-p)[:k]
            res.append(dict(key=self.labels[order[0]], prob=round(float(p[order[0]]), 4),
                            top=[dict(key=self.labels[i], prob=round(float(p[i]), 4)) for i in order]))
        return res


def recognize_recording(y, sr, clf, thresh_db=15.0, chunk=2048):
    """整段錄音 → 偵測並辨識每一下按鍵（與即時串流用同一套偵測流程）"""
    det = KeystrokeDetector(sr, thresh_db=thresh_db)
    kss = []
    for i in range(0, len(y), chunk):
        kss += det.feed(y[i:i + chunk])
    kss += det.feed(np.zeros(int(0.3 * sr), dtype=np.float32))   # 收尾，讓最後一下也能切出來
    if not kss:
        return []
    preds = clf.predict(np.stack([k.clip for k in kss]))
    return [dict(t=round(k.t, 3), snr_db=round(k.snr_db, 1), **p) for k, p in zip(kss, preds)]
