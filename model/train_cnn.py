"""CNN 主模型：Mel 頻譜圖 → SmallCNN / ResNet-18

  python train_cnn.py --raw <資料夾> --split blockcv     # 建議：5 折區塊交叉驗證，報 mean ± std
  python train_cnn.py --raw <資料夾>                      # 單次切分（auto）
  python train_cnn.py --raw <訓練資料夾> --split none --test-raw <外部資料夾...>
                                                         # 全部拿來訓練，訓練完直接測外部資料
  python train_cnn.py --arch resnet18                    # 換模型（預設 small）
  python train_cnn.py --no-noise-aug / --no-aug / --no-norm   # 消融
輸出：runs/<名稱>/  log.txt、result.json、confusion.png、best.pt（非 CV 時）
"""
import argparse, time, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import config, features, splits
from logutil import tee, data_tag


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():   # MacBook (Apple Silicon)
        return "mps"
    return "cpu"


class SmallCNN(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128), blk(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        return self.head(self.f(x))


class CoordAttSmallCNN(nn.Module):
    """Warm-startable SmallCNN + 4-subband impact-focused frequency residual head for adjacent-key disambiguation."""

    def __init__(self, n_cls):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128), blk(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_cls))
        self.freq_proj = nn.Sequential(
            nn.Conv2d(256, 40, 1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True),
        )
        self.freq_head = nn.Sequential(
            nn.LayerNorm(160),
            nn.Dropout(0.35),
            nn.Linear(160, n_cls),
        )
        nn.init.zeros_(self.freq_head[-1].weight)
        nn.init.zeros_(self.freq_head[-1].bias)

    def forward(self, x):
        feat = self.f(x)
        # Focus subband pooling on impact & bottom-out phases (columns 0..2 of 4 -> 0..112 ms) while preserving 4 freq bands
        impact = self.freq_proj(feat[:, :, :, :3])
        f_sub = 0.5 * (F.adaptive_avg_pool2d(impact, (4, 1)) + F.adaptive_max_pool2d(impact, (4, 1)))
        return self.head(feat) + self.freq_head(f_sub.flatten(1))


class SmallEnsembleCNN(nn.Module):
    """Single-checkpoint ensemble combining global SmallCNNs + frequency-subband CoordAttSmallCNN.

    Expects top-level checkpoint `mu=0.0, sd=1.0` so each branch applies its own exact `(mu, sd)` buffer and returns
    `log(mean_softmax_prob)`, making external `.softmax(1)` recover the exact probability average.
    """

    def __init__(self, n_cls, arches=("small", "small", "small_coord")):
        super().__init__()
        self.branches = nn.ModuleList(
            [CoordAttSmallCNN(n_cls) if a == "small_coord" else SmallCNN(n_cls) for a in arches]
        )
        self.register_buffer("mus", torch.zeros(len(arches), dtype=torch.float32))
        self.register_buffer("sds", torch.ones(len(arches), dtype=torch.float32))

    def forward(self, x):
        probs = []
        for idx, branch in enumerate(self.branches):
            normed = (x - self.mus[idx]) / self.sds[idx]
            probs.append(branch(normed).softmax(dim=1))
        mean_prob = torch.stack(probs, dim=0).mean(dim=0)
        return torch.log(mean_prob.clamp(min=1e-12))


def resnet18(n_cls, pretrained):
    import torchvision
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    w = m.conv1.weight.data.mean(1, keepdim=True)          # 3 通道 → 1 通道
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    if pretrained:
        m.conv1.weight.data = w
    m.fc = nn.Linear(m.fc.in_features, n_cls)
    return m


def build_model(arch, n_cls, pretrained=False):
    if arch == "resnet18":
        return resnet18(n_cls, pretrained)
    if arch == "small_coord":
        return CoordAttSmallCNN(n_cls)
    if arch == "small_ensemble":
        return SmallEnsembleCNN(n_cls)
    return SmallCNN(n_cls)


def augment(x, max_shift=6, f_mask=8, t_mask=8):
    """SpecAugment + 時間平移。x: (B,1,M,T)，已標準化"""
    B, _, M, T = x.shape
    x = x.clone()
    for i in range(B):
        s = np.random.randint(-max_shift, max_shift + 1)
        x[i] = torch.roll(x[i], s, dims=-1)
        f0 = np.random.randint(0, M - f_mask); fw = np.random.randint(0, f_mask + 1)
        t0 = np.random.randint(0, T - t_mask); tw = np.random.randint(0, t_mask + 1)
        x[i, :, f0:f0 + fw, :] = 0
        x[i, :, :, t0:t0 + tw] = 0
    return x


def save_confusion(y, p, labels, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, p, labels=range(len(labels)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


class Pipeline:
    """波形 → (augment) → 正規化 → Mel → 標準化。mu/sd 只用訓練資料計算"""
    def __init__(self, Xtr, norm, dev):
        self.norm, self.dev = norm, dev
        self.mel = features.MelSpec().to(dev)
        S = self.spec(torch.as_tensor(Xtr))
        self.mu, self.sd = S.mean().item(), S.std().item() + 1e-6

    def spec(self, xb):
        xb = xb.float()
        if self.norm:
            xb = features.max_norm(xb)
        with torch.no_grad():
            return self.mel(xb.to(self.dev))

    def __call__(self, xb):
        return ((self.spec(xb) - self.mu) / self.sd)[:, None]


def train_one(Xtr, ytr, Xte, yte, n_cls, a, dev, log):
    model = build_model(a.arch, n_cls, a.pretrained).to(dev)
    pipe = Pipeline(Xtr, not a.no_norm, dev)
    noise = None if a.no_noise_aug else features.NoiseAug(Xtr, p=a.noise_p, snr_lo=a.snr_lo, snr_hi=a.snr_hi)
    xt, yt = torch.as_tensor(Xtr), torch.as_tensor(ytr)
    steps = (len(yt) + a.bs - 1) // a.bs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps)
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); loss_sum = 0
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), a.bs):
            b = perm[i:i + a.bs]
            wav = xt[b]
            if noise is not None:
                wav = noise(wav)
            x = pipe(wav)
            if not a.no_aug:
                x = augment(x.cpu()).to(dev)
            loss = F.cross_entropy(model(x), yt[b].to(dev), label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item() * len(b)
        msg = f"  ep {ep:3d} loss {loss_sum/len(yt):.3f}"
        if Xte is not None and (ep % 10 == 0 or ep == a.epochs):
            p, _ = predict(model, pipe, Xte)
            msg += f"  test top1 {(p == yte).mean():.3f}"
        log.write(msg + f" ({time.time()-t0:.1f}s)\n")
        if ep % 20 == 0 or ep == a.epochs:
            print(msg)
    return model, pipe


def predict(model, pipe, X, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(pipe(torch.as_tensor(X[i:i + bs]))).softmax(1).cpu().numpy())
    prob = np.concatenate(out)
    return prob.argmax(1), prob


def topk(prob, y, k):
    return np.mean([yy in row for yy, row in zip(y, np.argsort(-prob, 1)[:, :k])])


def main():
    ap = argparse.ArgumentParser()
    splits.add_args(ap)
    ap.add_argument("--arch", choices=["small", "small_coord", "resnet18"], default="small")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--no-norm", action="store_true", help="消融：不做最大振幅正規化")
    ap.add_argument("--no-aug", action="store_true", help="消融：不做 SpecAugment / 時間平移")
    ap.add_argument("--no-noise-aug", action="store_true", help="消融：不加真實背景噪音")
    ap.add_argument("--noise-p", type=float, default=0.5, help="每筆加噪音的機率")
    ap.add_argument("--snr-lo", type=float, default=15.0)
    ap.add_argument("--snr-hi", type=float, default=35.0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", default=None)
    ap.add_argument("--test-raw", nargs="+", default=None, help="訓練完用模型測這些外部資料夾")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    abl = "".join(s for s, on in [("_nonorm", a.no_norm), ("_noaug", a.no_aug), ("_nonoise", a.no_noise_aug)] if on)
    seed_tag = f"_seed{a.seed}" if a.seed != 0 else ""   # 不同 seed 存不同資料夾，不會互相覆蓋
    name = a.name or f"{a.arch}_{data_tag(a.raw)}_{a.split}{abl}{seed_tag}"
    out = config.RUN_DIR / name
    tee(out / "report.txt")
    log = open(out / "log.txt", "w", encoding="utf-8")

    D = splits.load_data(a.raw)
    X = D["X"]
    labels = [k for k in config.KEYS if k in set(D["key"])]
    l2i = {k: i for i, k in enumerate(labels)}
    y = np.array([l2i[k] for k in D["key"]])
    folds = splits.make_folds(D, a)
    dev = get_device()
    print(f"device={dev} arch={a.arch} classes={len(labels)} 樣本={len(y)} → {out}")
    print(f"正規化={'off' if a.no_norm else 'on'}  SpecAug={'off' if a.no_aug else 'on'}  "
          f"噪音aug={'off' if a.no_noise_aug else f'on (p={a.noise_p}, SNR {a.snr_lo:g}~{a.snr_hi:g} dB)'}")

    res = dict(args=vars(a), folds=[])
    all_p, all_y = [], []
    for k, (tr, te) in enumerate(folds):
        has_te = len(te) > 0
        print(f"\n--- fold {k+1}/{len(folds)}：train {len(tr)} / test {len(te)} ---" if has_te else
              f"\n--- 全部 {len(tr)} 筆拿來訓練 ---")
        log.write(f"fold {k+1}\n")
        model, pipe = train_one(X[tr], y[tr], X[te] if has_te else None, y[te], len(labels), a, dev, log)
        if has_te:
            p, prob = predict(model, pipe, X[te])
            acc1, acc3 = (p == y[te]).mean(), topk(prob, y[te], 3)
            print(f"fold {k+1}: top-1 {acc1:.3f}  top-3 {acc3:.3f}")
            res["folds"].append(dict(top1=float(acc1), top3=float(acc3), n_test=int(len(te))))
            all_p.append(p); all_y.append(y[te])
        if len(folds) == 1:
            torch.save({"model": model.state_dict(), "arch": a.arch, "labels": labels,
                        "mu": pipe.mu, "sd": pipe.sd, "norm": not a.no_norm}, out / "best.pt")

    if all_p:
        t1 = [f["top1"] for f in res["folds"]]; t3 = [f["top3"] for f in res["folds"]]
        res.update(top1_mean=float(np.mean(t1)), top1_std=float(np.std(t1)),
                   top3_mean=float(np.mean(t3)), top3_std=float(np.std(t3)))
        save_confusion(np.concatenate(all_y), np.concatenate(all_p), labels, out / "confusion.png")
        pa, ya = np.concatenate(all_p), np.concatenate(all_y)
        print(f"\n=== 結果 ===")
        if len(folds) > 1:
            print(f"top-1 = {np.mean(t1):.3f} ± {np.std(t1):.3f}   top-3 = {np.mean(t3):.3f} ± {np.std(t3):.3f}（{len(folds)} 折）")
        else:
            print(f"top-1 = {t1[0]:.3f}   top-3 = {t3[0]:.3f}")
        print("各鍵 top-1：", "  ".join(f"{labels[c]}:{(pa[ya == c] == c).mean():.2f}" for c in range(len(labels))))
        print(f"混淆矩陣（所有 test 合併）：{out / 'confusion.png'}")
    json.dump(res, open(out / "result.json", "w"), indent=2, ensure_ascii=False)
    if len(folds) == 1:
        print(f"模型存在 {out / 'best.pt'}")
        if a.test_raw:
            from test_model import run_test
            run_test(out / "best.pt", a.test_raw)


if __name__ == "__main__":
    main()
