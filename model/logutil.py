"""把 print 同時寫到螢幕和檔案（結果自動存檔，不用再複製貼上）"""
import sys
from pathlib import Path


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def tee(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, f)
    print(f"[輸出同時存到 {path}]")
    return f


def data_tag(raw):
    return "+".join(Path(r).name.split("-2026")[0] for r in raw) if raw else "seg"
