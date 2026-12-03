"""鍵盤聲音錄音 + 自動切割（一個程式完成）

  python keyrec.py --user fufu
  python keyrec.py --user fufu --device 5        # 指定麥克風（--list 查編號）
  python keyrec.py --recut recordings/user-fufu/session-11262059   # 重新切割已錄好的資料

流程：視窗打開 → 開始錄音 → 你自由打字 → 按 Esc 結束
      → 自動用「你實際按下的鍵」當 label，切成一個個 0.15 秒的音檔

輸出：recordings/user-<你>/<時間>/
        audio.wav, events.csv            原始錄音與按鍵紀錄
        key_0/key_0_0001.wav ...         切好的片段（可直接拿去訓練）
"""
import argparse, csv, os, queue, sys, threading, time
import tkinter as tk
from datetime import datetime
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import maximum_filter1d

SR = 44100
KEYS = "0123456789abcdefghijklmnopqrstuvwxyz"
CLIP = 6615        # 0.15 秒
PRE = 0.02         # 按鍵聲峰值放在片段的 0.02 秒處
HP = 1000          # 找按鍵聲時只看 1 kHz 以上（低頻的風扇、電源雜訊會蓋過按鍵聲）


def key_envelope(y):
    """高通濾波後的能量包絡（5 ms 平滑），只用來「找」按鍵位置；存檔的片段仍是原始聲音"""
    x = sosfiltfilt(butter(4, HP, "hp", fs=SR, output="sos"), y.astype(np.float64))
    return np.convolve(x ** 2, np.ones(221) / 221, mode="same")


# ---------------- 錄音 ----------------
class Recorder:
    def __init__(self, path, device):
        self.q, self.n, self.sync, self.peak = queue.Queue(), 0, [], 0.0
        self.file = sf.SoundFile(path, "w", samplerate=SR, channels=1, subtype="PCM_16")
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=device,
                                     blocksize=512, callback=self._cb)
        self.th = threading.Thread(target=self._write, daemon=True)

    def _cb(self, data, frames, ti, status):
        self.n += frames
        self.sync.append((self.n, time.perf_counter()))
        self.peak = max(self.peak * 0.9, float(np.abs(data).max()))
        self.q.put(data.copy())

    def _write(self):
        while (d := self.q.get()) is not None:
            self.file.write(d)

    def start(self):
        self.th.start(); self.stream.start()

    def stop(self):
        self.stream.stop(); self.stream.close(); self.q.put(None); self.th.join(); self.file.close()
        s = np.array(self.sync)
        return np.polyfit(s[:, 1], s[:, 0], 1)      # 電腦時間 → 錄音樣本位置


# ---------------- 切割 ----------------
def cut(outdir, all_events):
    """all_events: [(key, 樣本位置)]，包含範圍外的鍵。回傳 (切出幾個, 報告文字)"""
    y, _ = sf.read(os.path.join(outdir, "audio.wav"), dtype="float32")
    env = key_envelope(y)
    floor = np.median(env) + 1e-15
    events = [(k, s) for k, s in all_events if len(k) == 1 and k in KEYS]   # 只切 0-9、a-z
    n_other = len(all_events) - len(events)
    all_times = np.sort(np.array([s for _, s in all_events]))                # 判斷「太接近」用全部按鍵
    if not events:
        return 0, "沒有 0-9、a-z 的按鍵"
    # 1. 整體延遲：試 -100~+400 ms 的每個延遲，看哪個延遲讓「所有按鍵位置」整體最大聲
    times = np.array([s for _, s in events])
    best, lag = -1.0, 0.0
    emax = maximum_filter1d(env, 261)          # 每個位置 ±3 ms 內的最大值
    for l in np.arange(-0.1, 0.4, 0.001) * SR:
        idx = (times + l).astype(int)
        idx = idx[(idx >= 0) & (idx < len(env))]
        if len(idx) == 0:
            continue
        sc = np.median(emax[idx])
        if sc > best:
            best, lag = sc, l
    if best < floor * 10 ** 0.8:       # 整體不到 8 dB：基本上聽不到按鍵聲
        return 0, ("✗ 錄音裡找不到清楚的按鍵聲。請確認麥克風沒有開降噪 / 音訊增強，"
                   "或用 --test 測試麥克風、用 --device 換一個")
    # 2. 找出「錄音裡很明顯、但沒有對應到任何按鍵紀錄」的聲音
    #    （範圍外的鍵在舊版沒被記錄、滑鼠點擊、咳嗽、敲桌子⋯），片段裡有這種聲音就略過
    pk, _ = find_peaks(env, height=floor * 10 ** 1.5, distance=int(0.08 * SR))
    near = np.searchsorted(all_times + lag, pk)
    unexplained = []
    for p, j in zip(pk, near):
        cands = [all_times[q] + lag for q in (j - 1, j) if 0 <= q < len(all_times)]
        # 按下聲 ±40 ms，或放開聲（按下後 40~250 ms）都算有對應
        if not any(-0.04 * SR <= p - c <= 0.25 * SR for c in cands):
            unexplained.append(p)
    unexplained = np.array(unexplained)
    # 3. 每一下在預估位置 ±25 ms 內找峰值，切出 0.15 秒
    pre, n_ok, cnt = int(PRE * SR), 0, {}
    skip = {"太接近其他按鍵": 0, "太小聲": 0, "片段裡有其他聲音": 0}
    snrs = []
    for k, s in events:
        j = np.searchsorted(all_times, s)
        prev_t = all_times[j - 1] if j > 0 else -1e12
        next_t = all_times[j + 1] if j + 1 < len(all_times) else 1e12
        if s - prev_t < 0.10 * SR or next_t - s < 0.15 * SR:
            skip["太接近其他按鍵"] += 1; continue
        a, b = int(s + lag - 0.025 * SR), int(s + lag + 0.025 * SR)
        if a < 0 or b > len(env):
            continue
        p = a + int(np.argmax(env[a:b]))
        snrs.append(10 * np.log10(env[p] / floor))
        if env[p] < floor * 10 or p - pre < 0 or p - pre + CLIP > len(y):
            skip["太小聲"] += 1; continue
        if len(unexplained) and np.any((unexplained >= p - pre) & (unexplained < p - pre + CLIP)):
            skip["片段裡有其他聲音"] += 1; continue
        cnt[k] = cnt.get(k, 0) + 1
        d = os.path.join(outdir, f"key_{k}")
        os.makedirs(d, exist_ok=True)
        sf.write(os.path.join(d, f"key_{k}_{cnt[k]:04d}.wav"), y[p - pre:p - pre + CLIP], SR, subtype="PCM_16")
        n_ok += 1
    snr = float(np.median(snrs)) if snrs else 0.0
    rep = (f"0-9 / a-z 按鍵 {len(events)} 下、範圍外按鍵 {n_other} 下（不切，但會避開它們的聲音）\n"
           f"切出 {n_ok} / {len(events)} 個片段（按鍵聲比背景高約 {snr:.0f} dB，> 20 dB 較理想；延遲 {lag / SR * 1000:.0f} ms）\n"
           f"略過：" + "、".join(f"{k} {v}" for k, v in skip.items()) + "\n"
           "每鍵：" + " ".join(f"{k}:{cnt[k]}" for k in sorted(cnt)))
    return n_ok, rep


# ---------------- 視窗 ----------------
class App:
    def __init__(self, root, outdir, device):
        self.root, self.outdir = root, outdir
        self.events, self.down, self.counts, self.done = [], set(), {}, False
        self.rec = Recorder(os.path.join(outdir, "audio.wav"), device)
        root.title("鍵盤錄音"); root.geometry("820x420"); root.configure(bg="white")
        tk.Label(root, text="● 錄音中　自由打字（0-9、a-z），速度不用快　｜　按 Esc 結束",
                 font=("Arial", 15), bg="white", fg="#C62828").pack(pady=15)
        self.typed = tk.Label(root, font=("Consolas", 30), bg="white", width=30)
        self.typed.pack(pady=10)
        self.info = tk.Label(root, font=("Consolas", 12), bg="white", fg="#444", justify="left")
        self.info.pack(pady=10)
        self.bar = tk.Canvas(root, width=400, height=12, bg="#EEE", highlightthickness=0)
        self.bar.pack(); self.lv = self.bar.create_rectangle(0, 0, 0, 12, fill="#4CAF50", width=0)
        self.warn = tk.Label(root, font=("Arial", 13, "bold"), bg="white", fg="#C62828")
        self.warn.pack(pady=8)
        root.bind("<KeyPress>", self.on_down); root.bind("<KeyRelease>", self.on_up)
        root.protocol("WM_DELETE_WINDOW", self.finish)
        self.rec.start(); self.tick(); self.update()
        root.focus_force()

    def tick(self):
        if not self.done:
            self.bar.coords(self.lv, 0, 0, min(400, int(400 * self.rec.peak * 4)), 12)
            self.root.after(50, self.tick)

    def update(self):
        s = "".join(k for k, _ in self.events if len(k) == 1)[-25:]
        self.typed.config(text=s or "（開始打字）")
        c = " ".join(f"{k}:{self.counts.get(k, 0)}" for k in KEYS[:10])
        c2 = " ".join(f"{k}:{self.counts[k]}" for k in KEYS[10:] if k in self.counts)
        n = sum(self.counts.values())
        self.info.config(text=f"已錄 {n} 下\n{c}\n{c2}")

    def on_down(self, e):
        t = time.perf_counter()
        if e.keysym == "Escape":
            return self.finish()
        k = self.name(e)
        if k in self.down:              # 長按自動重複，忽略
            return
        self.down.add(k)
        if not (len(k) == 1 and k in KEYS):
            # 範圍外的鍵：也記錄下來（切割時會避開它的聲音），但不算進資料
            self.events.append((k, t))
            if k == "??" or not k.isascii():
                self.warn.config(text="偵測到中文輸入法，請切換成英文")
            else:
                self.warn.config(text=f"「{k}」不在錄音範圍內，這一下不算（會自動避開它的聲音）")
            return
        if self.events and t - self.events[-1][1] < 0.15:
            self.warn.config(text="太快了，放慢一點")
        else:
            self.warn.config(text="")
        self.events.append((k, t))
        self.counts[k] = self.counts.get(k, 0) + 1
        self.update()

    @staticmethod
    def name(e):
        c = (e.char or "").lower()
        if len(c) == 1 and c in KEYS:
            return c
        return (e.keysym or "?").lower()

    def on_up(self, e):
        self.down.discard(self.name(e))

    def finish(self):
        if self.done:
            return
        self.done = True
        self.root.after(800, self._save)   # 多錄 0.8 秒，收最後一下的聲音
        self.warn.config(text="結束中，正在切割⋯")

    def _save(self):
        a, b = self.rec.stop()
        ev = [(k, a * t + b) for k, t in self.events]
        with open(os.path.join(self.outdir, "events.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["key", "sample"])
            w.writerows([(k, f"{s:.1f}") for k, s in ev])
        n, rep = cut(self.outdir, ev) if ev else (0, "沒有按鍵")
        open(os.path.join(self.outdir, "report.txt"), "w", encoding="utf-8").write(rep + "\n")
        print(f"\n輸出：{self.outdir}\n{rep}")
        self.warn.config(text="")
        self.typed.config(text="完成", font=("Arial", 28))
        self.info.config(text=rep + "\n\n可以關閉視窗了")
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)


def mic_test(device):
    print("麥克風：", sd.query_devices(device, "input")["name"])
    input("按 Enter 後安靜 2 秒，看到「打字」再用正常力道打字 6 秒⋯")
    r = sd.rec(8 * SR, samplerate=SR, channels=1, dtype="float32", device=device)
    time.sleep(2); print("打字！"); sd.wait()
    y = r[:, 0]; env = key_envelope(y)
    top = np.sort(env[int(2.3 * SR):])[-len(env) // 200:]
    snr = 10 * np.log10(np.median(top) / (np.median(env) + 1e-15))
    print(f"峰值 {np.abs(y).max():.3f}　按鍵聲比背景高約 {snr:.0f} dB　→ " +
          ("✓ 可以用" if snr >= 25 else "△ 勉強" if snr >= 18 else "✗ 不行：請關閉麥克風降噪 / 音訊增強，或換裝置"))
    if np.abs(y).max() > 0.98:
        print("⚠ 破音，請調低麥克風音量")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", help="你的代號（英數字）")
    ap.add_argument("--device", type=int, default=None, help="麥克風編號")
    ap.add_argument("--list", action="store_true", help="列出麥克風")
    ap.add_argument("--test", action="store_true", help="測試麥克風收按鍵聲的品質")
    ap.add_argument("--recut", metavar="資料夾", help="重新切割一個已經錄好的 session 資料夾")
    a = ap.parse_args()
    if a.recut:
        old = [d for d in os.listdir(a.recut) if d.startswith("key_")]
        if old:   # 舊的切割結果移到 _old_cut_時間/（底線開頭的資料夾訓練時會被忽略）
            bak = os.path.join(a.recut, "_old_cut_" + datetime.now().strftime("%m%d%H%M%S"))
            os.makedirs(bak)
            for d in old:
                os.rename(os.path.join(a.recut, d), os.path.join(bak, d))
        with open(os.path.join(a.recut, "events.csv"), encoding="utf-8") as f:
            ev = [(r["key"], float(r["sample"])) for r in csv.DictReader(f)]
        n, rep = cut(a.recut, ev)
        open(os.path.join(a.recut, "report.txt"), "w", encoding="utf-8").write(rep + "\n")
        print(rep); return
    if a.list:
        print(sd.query_devices()); return
    if a.test:
        mic_test(a.device); return
    if not a.user or not a.user.isalnum():
        ap.error("請給 --user 你的代號（英數字），例如 --user fufu")
    outdir = os.path.join("recordings", f"user-{a.user.lower()}",
                          "session-" + datetime.now().strftime("%m%d%H%M"))
    os.makedirs(outdir, exist_ok=True)
    print("麥克風：", sd.query_devices(a.device, "input")["name"], "\n輸出：", outdir)
    root = tk.Tk(); App(root, outdir, a.device); root.mainloop()


if __name__ == "__main__":
    main()
