"""全專案共用設定。改這裡就好，其他程式都會讀這份。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"          # 預設資料位置；也可用 --raw 指定其他資料夾
SEG_PATH = ROOT / "data" / "segments.npz"  # segment.py 的輸出
PLOT_DIR = ROOT / "data" / "seg_plots"     # 切割結果的檢查圖
RUN_DIR = ROOT / "runs"                    # 模型與結果

# ---- 錄音規格（組內約定）----
SR = 44100              # 44.1 kHz、單聲道、wav
SCENARIOS = ["laptop", "phone", "zoom"]   # 內建麥克風 / 手機側錄 / Zoom
# 資料夾結構沒標示時的預設值
DEFAULT_SCENARIO = "laptop"
DEFAULT_USER = "u0"
DEFAULT_SESSION = "s1"
KEYS = [str(i) for i in range(10)] + [chr(c) for c in range(ord("a"), ord("z") + 1)]  # 36 類

# ---- 切割參數 ----
SEG_LEN = 6615          # 每個按鍵的樣本數 = 0.15 秒（對齊資料組切好的 *_clean.wav）
PRE = 0.02              # 從波峰往前多取幾秒，避免切掉按下瞬間
MIN_GAP = 0.20          # 兩次按鍵最少相隔幾秒（同一檔內）
THRESH_DB = 15.0        # 能量包絡比背景噪音（中位數）高幾 dB 才算按鍵；漏抓就調低、誤抓就調高

# ---- 頻譜圖參數 ----
N_FFT = 1024
HOP = 105               # 6615 / 105 = 63 => 64 個 time frame
N_MELS = 64             # => 64 x 64 的 Mel 頻譜圖
