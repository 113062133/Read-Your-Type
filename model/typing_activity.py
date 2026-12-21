"""One-second typing activity demo. No key labels, event times or audio files."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample_poly

SR = 44100
ROOT = Path(__file__).resolve().parents[1] / "making_data"
MODEL = ROOT / "typing-activity.npz"
FIELD_MODEL = ROOT / "typing-activity-field.npz"
SPEECH_MODEL = ROOT / "typing-activity-speech.npz"
GATE_MODEL = ROOT / "typing-activity-gate.npz"
SENSITIVE_CUTOFF = 0.65


def summary(audio):
    """One order-independent distribution of spectral energy per full second."""
    x = np.asarray(audio, dtype=np.float32)
    if x.shape != (SR,) or not np.isfinite(x).all():
        raise ValueError("Expected one second of finite mono audio at 44.1 kHz")
    # Pool spectrum statistics across the entire second. Discard frame order.
    frames = x.reshape(100, 441)
    power = np.abs(np.fft.rfft(frames * np.hanning(441), axis=1)) ** 2
    bands = np.add.reduceat(power[:, 1:], [0, 3, 7, 13, 21, 31, 45, 65, 90, 125, 165], axis=1)
    bands = np.column_stack((bands, bands.sum(axis=1)))
    db = 10 * np.log10(bands + 1e-12)
    q = np.percentile(db, [10, 50, 75, 90, 95, 99, 100], axis=0)
    shape = 10 * np.log10(bands.mean(axis=0) + 1e-12)
    return np.concatenate(((q - q[1]).ravel(), db.std(axis=0),
                           shape - shape[-1], q[-1] - q[-1, -1])).astype(np.float32)


class ActivityModel:
    """Portable forest evaluator for the recorder environment (NumPy only)."""
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as weights:
            self.roots = weights["roots"]
            self.children = weights["children"]
            self.feature = weights["feature"]
            self.threshold = weights["threshold"]
            self.outputs = weights["outputs"]
            self.cutoff = float(weights["cutoff"])

    def scores(self, features):
        x = np.asarray(features, dtype=np.float32)
        nodes = np.tile(self.roots, (len(x), 1))
        for _ in range(32):
            rows, trees = np.nonzero(self.feature[nodes] >= 0)
            if not len(rows):
                return self.outputs[nodes].mean(axis=1)
            parent = nodes[rows, trees]
            side = (x[rows, self.feature[parent]] > self.threshold[parent]).astype(int)
            nodes[rows, trees] = self.children[parent, side]
        raise ValueError("Invalid activity model depth")

    def estimate(self, features, *, cutoff=None):
        threshold = self.cutoff if cutoff is None else cutoff
        confidence, count = self.scores(features).T
        return np.where(confidence >= threshold, np.maximum(1, np.rint(count)), 0).astype(int)


def compare_activity(base, field, features):
    """Identical whole seconds for all three decisions. No counts or key events."""
    original = base.scores(features)[:, 0]
    return {"standard": original >= base.cutoff,
            "sensitive": original >= SENSITIVE_CUTOFF,
            "field": field.scores(features)[:, 0] >= field.cutoff}


def microphone():
    import sounddevice as sd
    try:
        sd.check_input_settings(samplerate=SR, channels=1, dtype="float32")
        rate = SR
    except sd.PortAudioError:
        rate = 48000
    return sd.InputStream(samplerate=rate, channels=1, dtype="float32")


def read_second(stream):
    rate = int(stream.samplerate)
    block, dropped = stream.read(rate)
    if dropped:
        raise RuntimeError("收音中斷，請關閉其他錄音程式再重試。")
    if rate != SR:
        block = resample_poly(block, SR, rate, axis=0)
    return summary(block[:, 0])


def live(model, *, sensitive=False):
    if sensitive:
        print("高靈敏度模式只顯示打字活動，碰到鍵帽也可能觸發。")
    print("每秒顯示一次估計值，不儲存聲音。按 Ctrl+C 停止。", flush=True)
    with microphone() as stream:
        while True:
            count = model.estimate([read_second(stream)], cutoff=SENSITIVE_CUTOFF if sensitive else None)[0]
            message = "有打字聲" if count else "未偵測到打字聲"
            if count and not sensitive:
                message += f"，約 {count} 下"
            print(f"\r{message:<30}", end="", flush=True)


def collect(model, scene):
    """Evaluate a prompted trial. Never train on these validation windows."""
    directory = ROOT / "activity-checks"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    print("共三段，各 20 秒。只保留每秒統計特徵，不存錄音或文字。")
    input("請將終端機和空白文件並排，按 Enter 後點入空白文件。全程看提示，不用切回終端機。")
    prompts = {"background": "保持環境原樣，不要碰鍵盤",
               "normal": "正常力道，每秒約兩下", "light": "輕按，每秒約兩下"}
    for prompt in prompts.values():
        print(f"下一段：{prompt}。5 秒後開始，請只輸入無敏感性的測試內容。", flush=True)
        time.sleep(5)
        with microphone() as stream:
            block = []
            for remaining in range(20, 0, -1):
                print(f"\r{prompt}，剩 {remaining:2d} 秒", end="", flush=True)
                block.append(read_second(stream))
            features = np.stack(block)
        print("\n停止", flush=True)
        rows.append(features)
        detected = np.count_nonzero(model.estimate(features))
        print(f"{prompt}：20 秒中有 {detected} 秒判為打字。")
    path = directory / f"{scene}-{time.time_ns()}.npz"
    np.savez_compressed(path, features=np.stack(rows), conditions=list(prompts))
    print(f"只儲存每秒統計特徵和提示類別：{path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", action="store_true")
    modes.add_argument("--check", choices=("quiet", "noisy"))
    parser.add_argument("--sensitive", action="store_true", help="搭配 --live 使用，只顯示每秒有無打字聲")
    args = parser.parse_args()
    if args.sensitive and not args.live:
        parser.error("--sensitive 僅適用於 --live，補測使用原始設定。")
    if not MODEL.is_file():
        parser.error("請先執行 .venv-separation/bin/python model/train_activity.py")
    model = ActivityModel()
    try:
        if args.live:
            live(model, sensitive=args.sensitive)
        else:
            collect(model, args.check)
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
