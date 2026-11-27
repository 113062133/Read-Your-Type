"""把資料整理成固定長度的按鍵片段 → data/segments.npz

- 已切好的片段（key_X_NNN_clean.wav）：裁切/補零成 SEG_LEN，波峰對齊在 PRE 秒處
- 整段錄音：自動偵測波峰後切割

用法：
  python segment.py --raw "../audio-20261119T123427Z-1-001/audio"
  python segment.py --plot         # 輸出檢查圖（整段錄音的切割圖 + 各鍵片段疊圖）
  python segment.py --expect 25    # 整段錄音每檔預期按幾下，偵測數不同會警告
"""
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks
import config
from data_index import scan


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)  # 保險：若不小心錄成雙聲道就平均
    if sr != config.SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=config.SR)
    return y


def envelope(y, win=441):
    """10ms 平滑的能量包絡"""
    e = y.astype(np.float64) ** 2
    return np.convolve(e, np.ones(win) / win, mode="same")


def detect(y, thresh_db=config.THRESH_DB):
    env = envelope(y)
    thr = np.median(env) * 10 ** (thresh_db / 10)
    peaks, _ = find_peaks(env, height=thr, distance=int(config.MIN_GAP * config.SR))
    return peaks, env, thr


def fix_len(seg, peak=None):
    """裁成 SEG_LEN：太長就以波峰為準往前留 PRE 秒；太短就補零"""
    L, pre = config.SEG_LEN, int(config.PRE * config.SR)
    if len(seg) > L:
        if peak is None:
            peak = int(np.argmax(np.abs(seg)))
        s = min(max(0, peak - pre), len(seg) - L)
        seg = seg[s:s + L]
    elif len(seg) < L:
        seg = np.pad(seg, (0, L - len(seg)))
    return seg


def cut(y, peaks):
    pre = int(config.PRE * config.SR)
    return [fix_len(y[max(0, p - pre):max(0, p - pre) + config.SEG_LEN]) for p in peaks]


def plot_long(y, env, thr, peaks, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(y)) / config.SR
    fig, ax = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
    ax[0].plot(t, y, lw=0.3)
    for p in peaks:
        s = p / config.SR - config.PRE
        ax[0].axvspan(s, s + config.SEG_LEN / config.SR, color="orange", alpha=0.3)
    ax[1].semilogy(t, env + 1e-12, lw=0.5)
    ax[1].axhline(thr, color="r", ls="--")
    ax[0].set_title(f"{out.stem}: {len(peaks)} keystrokes")
    fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)


def plot_clips(X, keys, out_dir):
    """每個鍵畫一張：所有片段疊在一起，檢查對齊與有沒有怪檔"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(config.SEG_LEN) / config.SR
    for k in sorted(set(keys)):
        idx = np.where(keys == k)[0]
        fig, ax = plt.subplots(figsize=(10, 3))
        for i in idx:
            ax.plot(t, X[i], lw=0.4, alpha=0.5)
        ax.axvline(config.PRE, color="r", ls="--", lw=0.8)
        ax.set_title(f"key {k}: {len(idx)} clips"); ax.set_xlabel("s")
        fig.tight_layout(); fig.savefig(out_dir / f"clips_key_{k}.png", dpi=80); plt.close(fig)


def build(raw=None, thresh_db=config.THRESH_DB, plot=False, expect=None, verbose=True):
    """掃描 raw 資料夾 → (X, meta dict)；segment.py 與 eval_external.py 共用"""
    items, bad = scan(raw)
    if bad and verbose:
        print(f"[提醒] {raw or config.RAW_DIR}: {len(bad)} 個 wav 無法辨識，已略過（python data_index.py 看清單）")
    if not items:
        raise SystemExit(f"{raw or config.RAW_DIR} 底下沒有可用的 wav")
    if plot:
        config.PLOT_DIR.mkdir(parents=True, exist_ok=True)

    X, meta = [], {k: [] for k in ["key", "scenario", "user", "session", "idx", "fname"]}

    def add(seg, it, idx):
        X.append(seg)
        for k in ["key", "scenario", "user", "session"]:
            meta[k].append(it[k])
        meta["idx"].append(idx)
        meta["fname"].append(it["path"].name)

    n_long = 0
    for it in items:
        y = load(it["path"])
        if it["kind"] == "clip":
            add(fix_len(y), it, it["idx"])
        else:
            n_long += 1
            peaks, env, thr = detect(y, thresh_db)
            if expect and len(peaks) != expect:
                print(f"[檢查] {it['path'].name}: 偵測到 {len(peaks)} 下，預期 {expect}")
            if plot:
                plot_long(y, env, thr, peaks, config.PLOT_DIR / f"{it['path'].stem}.png")
            for j, seg in enumerate(cut(y, peaks)):
                add(seg, it, j)

    X = np.stack(X).astype(np.float32)
    M = {k: np.array(v) for k, v in meta.items()}
    if plot:
        plot_clips(X, M["key"], config.PLOT_DIR)
    if verbose:
        print(f"{raw or config.RAW_DIR}: {len(items) - n_long} 個片段檔 + {n_long} 個整段錄音 → {len(X)} 個按鍵片段")
    return X, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help=f"資料根目錄（預設 {config.RAW_DIR}）")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--expect", type=int, default=None)
    ap.add_argument("--thresh-db", type=float, default=config.THRESH_DB)
    a = ap.parse_args()
    X, M = build(a.raw, a.thresh_db, a.plot, a.expect)
    config.SEG_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.SEG_PATH, X=X, **M)
    from collections import Counter
    print(f"已存到 {config.SEG_PATH}")
    print("每鍵樣本數", {str(k): v for k, v in sorted(Counter(M["key"]).items())})


if __name__ == "__main__":
    main()
