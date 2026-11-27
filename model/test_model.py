"""用訓練好的模型（train_cnn.py 存的 best.pt）測試外部資料夾。

  python test_model.py --ckpt runs/<名稱>/best.pt --test "<資料夾1>" ["<資料夾2>" ...]

每個資料夾分別報告，最後再合併報告：top-1 / top-3、各鍵準確率、混淆矩陣、答錯的檔案。
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import features
from segment import build


def load_model(ckpt_path):
    from train_cnn import build_model
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    labels = ck["labels"]
    m = build_model(ck["arch"], len(labels))
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck


def predict(model, ck, X):
    if ck["norm"]:
        X = features.max_norm(X)
    S = (features.mel_spec(X) - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        return model(torch.from_numpy(S[:, None]).float()).softmax(1).numpy()


def report(name, prob, y, fnames, labels, out_png=None):
    pred_i = prob.argmax(1)
    pred = np.array([labels[i] for i in pred_i])
    k = min(3, len(labels))
    top3 = np.array([[labels[i] for i in row] for row in np.argsort(-prob, 1)[:, :k]])
    acc1 = (pred == y).mean()
    acc3 = np.mean([yy in row for yy, row in zip(y, top3)])
    print(f"\n=== {name}：{len(y)} 筆 ===")
    print(f"top-1 acc = {acc1:.3f}   top-{k} acc = {acc3:.3f}")
    unseen = sorted(set(y) - set(labels))
    if unseen:
        print(f"[警告] 有模型沒學過的鍵 {unseen}，這些一定答錯")
    print("各鍵：", "  ".join(f"{kk}:{(pred[y == kk] == kk).mean():.2f}({(y == kk).sum()})" for kk in sorted(set(y))))
    print("預測分布：", dict(sorted(Counter(map(str, pred)).items())))
    wrong = np.where(pred != y)[0]
    if len(wrong):
        show = ", ".join(f"{fnames[i]}→{pred[i]}" for i in wrong[:20])
        print(f"答錯 {len(wrong)} 筆：{show}{' ...' if len(wrong) > 20 else ''}")
    if out_png is not None:
        from train_cnn import save_confusion
        l2i = {l: i for i, l in enumerate(labels)}
        mask = np.array([yy in l2i for yy in y])
        if mask.any():
            save_confusion(np.array([l2i[yy] for yy in y[mask]]), pred_i[mask], labels, out_png)
            print(f"混淆矩陣：{out_png}")
    return acc1


def run_test(ckpt_path, test_dirs):
    import sys
    from logutil import _Tee
    out_dir = Path(ckpt_path).parent
    if not isinstance(sys.stdout, _Tee):   # 單獨執行時也存檔；從 train_cnn 呼叫時已經在存了
        from logutil import tee
        tee(out_dir / "test_report.txt")
    model, ck = load_model(ckpt_path)
    labels = ck["labels"]
    allp, ally, allf = [], [], []
    for d in test_dirs:
        X, M = build(d)
        p = predict(model, ck, X)
        tag = Path(d).name
        report(tag, p, M["key"], M["fname"], labels, out_dir / f"test_{tag}_confusion.png")
        allp.append(p); ally.append(M["key"]); allf.append(M["fname"])
    if len(test_dirs) > 1:
        report("全部測試集合併", np.concatenate(allp), np.concatenate(ally), np.concatenate(allf),
               labels, out_dir / "test_all_confusion.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", nargs="+", required=True, help="測試資料夾（可多個）")
    a = ap.parse_args()
    run_test(a.ckpt, a.test)


if __name__ == "__main__":
    main()
