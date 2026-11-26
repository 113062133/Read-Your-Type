"""掃描資料夾、從路徑解析出 label 與 metadata。支援兩種格式：

(A) 資料組目前的格式：已切好的單一按鍵片段（每檔 = 一下）
      .../key_0/key_0_001_clean.wav
      檔名開頭 key_<鍵>_<編號>，編號 = 按的先後順序
      也接受 key_<鍵>_<標籤>_<編號>（例如 key_1_p1_001），標籤會當成 session
    情境 / 使用者 / session 用「上層資料夾名稱」標示，沒有就用 config 裡的預設值：
      <情境>/        laptop、phone、zoom
      user-<名字>/   例如 user-fufu
      session-<代號>/ 例如 session-s2
    例：audio/zoom/user-fufu/session-s2/key_a/key_a_001_clean.wav
    其他資料夾名稱（例如 audio、audio-2026...）會被忽略。

(B) 整段錄音（一檔按同一鍵 N 下，交給 segment.py 自動切）：
      {scenario}_{user}_{key}_{session}.wav，例如 laptop_fufu_a_s1.wav

用法：python data_index.py [--raw 資料夾]
"""
import re
import argparse
from pathlib import Path
from collections import Counter
import config

LONG_RE = re.compile(r"^(?P<scenario>[a-z]+)_(?P<user>[a-z0-9]+)_(?P<key>[0-9a-z])_(?P<session>[a-z0-9]+)$")
CLIP_RE = re.compile(r"^key_(?P<key>[0-9a-z])_(?:(?P<tag>[a-z0-9]*[a-z][a-z0-9]*)_)?(?P<idx>\d+)")


def _meta_from_dirs(parts):
    m = dict(scenario=config.DEFAULT_SCENARIO, user=config.DEFAULT_USER, session=None)
    for d in parts:
        d = d.lower()
        if d in config.SCENARIOS:
            m["scenario"] = d
        elif d.startswith("user-"):
            m["user"] = d[5:]
        elif d.startswith("session-"):
            m["session"] = d[8:]
    return m


def scan(raw_dir=None):
    raw_dir = Path(raw_dir or config.RAW_DIR)
    items, bad = [], []
    for p in sorted(raw_dir.rglob("*.wav")):
        if any(part.startswith("_") for part in p.relative_to(raw_dir).parts[:-1]):
            continue          # 底線開頭的資料夾（_old_cut、_舊資料⋯）一律忽略
        stem = p.stem.lower()
        m = CLIP_RE.match(stem)
        if m and m["key"] in config.KEYS:
            meta = _meta_from_dirs(p.relative_to(raw_dir).parts[:-1])
            if meta["session"] is None:
                # 沒有 session-xxx 資料夾時：檔名有標籤就用標籤（key_1_p1_001 → p1），
                # 否則用資料根目錄名稱，讓不同批資料自動成為不同 session
                meta["session"] = m["tag"] or raw_dir.name.lower().replace("_", "-")
            items.append(dict(path=p, kind="clip", key=m["key"], idx=int(m["idx"]), **meta))
            continue
        m = LONG_RE.match(stem)
        if m and m["scenario"] in config.SCENARIOS and m["key"] in config.KEYS:
            items.append(dict(path=p, kind="long", idx=0, **m.groupdict()))
            continue
        bad.append(p)
    return items, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help=f"資料根目錄（預設 {config.RAW_DIR}）")
    a = ap.parse_args()
    items, bad = scan(a.raw)
    print(f"合法檔案 {len(items)} 個（片段 {sum(i['kind']=='clip' for i in items)}、"
          f"整段錄音 {sum(i['kind']=='long' for i in items)}），無法辨識 {len(bad)} 個")
    for p in bad:
        print("  略過：", p)
    for k in ["scenario", "user", "session"]:
        print(f"{k:8s}", dict(Counter(i[k] for i in items)))
    keys = Counter(i["key"] for i in items)
    print("每鍵檔案數", {k: keys[k] for k in config.KEYS if k in keys})
    missing = [k for k in config.KEYS if k not in keys]
    if missing:
        print("還沒有資料的鍵：", " ".join(missing))


if __name__ == "__main__":
    main()
