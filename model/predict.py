"""用訓練好的模型預測一段連續打字的錄音（demo 的雛形）

  python predict.py runs/<名稱>/best.pt some_typing.wav
"""
import sys
import numpy as np, torch
import config, features
from segment import load, detect, cut
from train_cnn import build_model


def main(ckpt_path, wav):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    labels = ck["labels"]
    model = build_model(ck["arch"], len(labels))
    model.load_state_dict(ck["model"]); model.eval()
    y = load(wav)
    peaks, _, _ = detect(y)
    X = np.stack(cut(y, peaks)).astype(np.float32)
    if ck["norm"]:
        X = features.max_norm(X)
    S = (features.mel_spec(X) - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        prob = model(torch.from_numpy(S[:, None])).softmax(1)
    top = prob.topk(min(3, len(labels)), 1)
    print("預測：", "".join(labels[i] for i in top.indices[:, 0]))
    for n, (ps, ix) in enumerate(zip(top.values, top.indices)):
        print(f"  #{n+1}: " + "  ".join(f"{labels[i]}({p:.2f})" for p, i in zip(ps, ix)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
