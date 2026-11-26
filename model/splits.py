"""資料切分。不要用 random！同一次錄音的按鍵太像，隨機切會讓準確率虛高。

  --split auto      : 有 2 個以上 session 就用 session，否則退回 time（預設）
  --split session   : 留一部分 session 當 test
  --split time      : 每個鍵依按的先後順序，最後 test-size 比例當 test
                      （只有一個 session 時的折衷：比 random 不容易虛高）
  --split user      : 留一部分使用者當 test（跨使用者實驗）
  --split random    : 只用來對照「虛高」有多嚴重
  --split blockcv   : 區塊交叉驗證（建議）：每個鍵依編號切成 --folds 段，每段輪流當 test，
                      所以早錄 / 晚錄的資料都會被測到；報告 mean ± std
  --split none      : 全部拿來訓練、不切 test（訓練最終模型，再用 test_model.py 測外部資料）
  --train-scenario / --test-scenario : 跨情境，例如 laptop 訓練、zoom 測試
"""
import numpy as np
import config
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def add_args(ap):
    ap.add_argument("--raw", nargs="+", default=None,
                    help="直接讀這些資料夾（可多個，會合併）；不給就讀 segment.py 存的 segments.npz")
    ap.add_argument("--split", choices=["auto", "session", "time", "blockcv", "user", "random", "none"], default="auto")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--folds", type=int, default=5, help="--split blockcv 的折數")
    ap.add_argument("--train-scenario", nargs="+", default=None, help="預設全部")
    ap.add_argument("--test-scenario", nargs="+", default=None, help="預設同 train")
    ap.add_argument("--seed", type=int, default=0)


def make_split(D, a):
    n = len(D["key"])
    scen = D["scenario"]
    tr_s = a.train_scenario or sorted(set(scen))
    te_s = a.test_scenario or tr_s
    tr_pool = np.where(np.isin(scen, tr_s))[0]
    te_pool = np.where(np.isin(scen, te_s))[0]
    if len(tr_pool) == 0 or len(te_pool) == 0:
        raise SystemExit(f"情境 {tr_s} 或 {te_s} 沒有資料，現有情境：{sorted(set(scen))}")

    split = a.split
    if split == "none":
        return np.union1d(tr_pool, te_pool), np.array([], dtype=int)
    if split == "auto":
        n_sess = len(set(zip(D["user"], D["session"])))
        split = "session" if n_sess >= 2 else "time"
        print(f"[split=auto] 共 {n_sess} 個 user/session → 使用 {split} 切分")

    if split == "time":
        tr, te = [], []
        grp = np.char.add(np.char.add(np.char.add(D["key"], "|"), D["user"]), np.char.add("|", D["session"]))
        for g in np.unique(grp):
            idx = np.where(grp == g)[0]
            idx = idx[np.argsort(D["idx"][idx], kind="stable")]
            n_te = max(1, int(round(len(idx) * a.test_size)))
            tr += list(idx[:-n_te]); te += list(idx[-n_te:])
        tr, te = np.array(tr), np.array(te)
        return np.intersect1d(tr, tr_pool), np.intersect1d(te, te_pool)

    if split == "random":
        idx = np.union1d(tr_pool, te_pool)
        tr, te = train_test_split(idx, test_size=a.test_size, random_state=a.seed, stratify=D["key"][idx])
        return np.intersect1d(tr, tr_pool), np.intersect1d(te, te_pool)

    groups = D["user"] if split == "user" else np.char.add(np.char.add(D["user"], "/"), D["session"])
    ug = np.unique(groups)
    if len(ug) < 2:
        raise SystemExit(f"--split {split} 至少需要 2 個不同的 {split}，目前只有 {list(ug)}")
    gss = GroupShuffleSplit(n_splits=1, test_size=a.test_size, random_state=a.seed)
    gtr, gte = next(gss.split(ug, groups=ug))
    tr_g, te_g = ug[gtr], ug[gte]
    tr = tr_pool[np.isin(groups[tr_pool], tr_g)]
    te = te_pool[np.isin(groups[te_pool], te_g)]
    print(f"train groups: {[str(g) for g in tr_g]}\ntest  groups: {[str(g) for g in te_g]}")
    if len(tr) == 0 or len(te) == 0:
        raise SystemExit("切完 train 或 test 是空的，請檢查 --split / --*-scenario 設定")
    return tr, te


def _groups(D):
    return np.char.add(np.char.add(np.char.add(D["key"], "|"), D["user"]), np.char.add("|", D["session"]))


def make_folds(D, a):
    """回傳 [(train_idx, test_idx), ...]。blockcv 回傳 K 組，其他 split 回傳 1 組"""
    if a.split != "blockcv":
        return [make_split(D, a)]
    scen = D["scenario"]
    pool = np.where(np.isin(scen, a.train_scenario or sorted(set(scen))))[0]
    grp = _groups(D)
    blocks = [[] for _ in range(a.folds)]
    for g in np.unique(grp[pool]):
        idx = pool[grp[pool] == g]
        idx = idx[np.argsort(D["idx"][idx], kind="stable")]
        for j, b in enumerate(np.array_split(idx, a.folds)):
            blocks[j] += list(b)
    folds = []
    for j in range(a.folds):
        te = np.array(sorted(blocks[j]))
        tr = np.setdiff1d(pool, te)
        folds.append((tr, te))
    print(f"[blockcv] {a.folds} 折，每折 test 約 {np.mean([len(t) for _, t in folds]):.0f} 筆")
    return folds


def load_segments(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def load_data(raw=None):
    """raw=None → 讀 segments.npz；raw=[資料夾,...] → 直接切/讀並合併"""
    if not raw:
        return load_segments(config.SEG_PATH)
    from segment import build
    parts = [build(r) for r in raw]
    D = {"X": np.concatenate([X for X, _ in parts])}
    for k in parts[0][1]:
        D[k] = np.concatenate([M[k] for _, M in parts])
    return D
