# 鍵盤聲音辨識 API

上傳音檔與 WebSocket 串流解碼後共用 `prepare_pcm`。它會拒絕 NaN 和無限值，將多聲道音檔平均混成單聲道，並將 Float32 取樣值限制在 [-1, 1]。這一步保留原取樣率，不依照每包音量調整增益。

後續只有整段錄音上傳會使用 ClearVoice 扣除人聲。串流沒有這個步驟。

```
瀏覽器麥克風 ──(WebSocket，PCM 串流)──▶ 後端：偵測按鍵 → 切 0.15 秒 → CNN ──(JSON)──▶ 網頁顯示
```

## 啟動

```bash
python -m pip install -r requirements_api.txt
python api_server.py --model runs/<實驗名稱>/best.pt --port 8000
```

- Demo 頁：<http://localhost:8000>，不需要前端就能直接用麥克風測試。
- 自動產生的 API 文件（可以直接在網頁上試）：<http://localhost:8000/docs>
- 已開啟 CORS，前端放在其他網址或 port 也可以直接呼叫。

## 介面一覽

| 方法 | 路徑 | 用途 |
|---|---|---|
| GET | `/api/health` | 服務狀態、模型資訊、可辨識的鍵 |
| POST | `/api/predict/clip` | 上傳**一下按鍵**的 wav → 預測 |
| POST | `/api/predict/recording` | 上傳**一段錄音**的 wav → 每一下按鍵的預測與組合文字 |
| WS | `/ws/stream` | **即時串流**（demo 主要用這個） |

## 1. 即時串流 `WS /ws/stream`（建議 demo 使用）

**連線**：`ws://<後端>:8000/ws/stream?sr=44100&fmt=f32`

| 參數 | 說明 |
|---|---|
| `sr` | 送出音訊的取樣率（瀏覽器通常是 44100 或 48000，後端會自動轉換） |
| `fmt` | `f32`（Float32Array，預設）或 `i16`（Int16Array） |
| `thresh_db` | 按鍵偵測門檻，預設約 10.9 dB |

前端以 binary 訊息傳送單聲道 PCM。網站每次送 1024 個樣本，48 kHz 時約 21 ms。停止時先送最後一包 PCM，再送文字訊息 `finish`。後端完成待處理的按鍵後回覆 `{"type":"done"}`。

**後端 → 前端**：JSON 文字訊息

```json
{"type": "ready", "labels": ["0","1","2","3","4","5","6","7","8","9"], "sr": 48000}

{"type": "key", "key": "3", "prob": 0.82, "uncertain": false,
 "top": [{"key": "3", "prob": 0.82}, {"key": "2", "prob": 0.11}, {"key": "4", "prob": 0.04}],
 "t": 12.345, "snr_db": 21.3, "latency_ms": 215,
 "decision": {"t": 12.345, "key": "3", "prob": 0.82, "status": "accepted", "output_key": "3"}}

{"type": "decision", "t": 12.8, "key": "non_key", "prob": 0.8, "status": "non_key", "output_key": null}

{"type": "level", "rms": 0.0123}
```

| 欄位 | 說明 |
|---|---|
| `key` / `prob` | 預測的鍵與機率 |
| `uncertain` | 機率 < 0.4 時為 true，建議顯示成灰色 |
| `top` | 機率最高的三個候選 |
| `decision` | 模型原始判斷。未輸出的候選以獨立的 `type: "decision"` 訊息回傳 |
| `t` | 按鍵發生時間（從連線開始算，秒） |
| `snr_db` | 按鍵聲比背景大多少，太低（< 15）代表聲音不清楚 |
| `latency_ms` | 按下到收到結果的延遲，約 200～300 ms |
| `level` | 每 0.5 秒一次的音量，可以畫音量條 |

**前端擷取麥克風的重點**（完整範例見 `static/demo.html`）：

```js
const stream = await navigator.mediaDevices.getUserMedia({ audio: {
  channelCount: 1,
  echoCancellation: false,   // 一定要關，否則瀏覽器會把按鍵聲當噪音消掉
  noiseSuppression: false,
  autoGainControl: false } });
const ctx = new AudioContext({ sampleRate: 44100 });
// 用 AudioWorklet 取得 Float32 PCM，每 2048 個樣本 ws.send(buffer)
const ws = new WebSocket(`ws://localhost:8000/ws/stream?sr=${ctx.sampleRate}&fmt=f32`);
ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.type === "key") show(m.key); };
```

## 2. 上傳整段錄音 `POST /api/predict/recording`

`multipart/form-data`，欄位 `file` = wav 或 flac（可選參數 `?thresh_db=10.9`）。

```bash
curl -F "file=@typing.wav" http://localhost:8000/api/predict/recording
```

```json
{"text": "3141592", "n_keys": 7, "duration_sec": 5.2, "elapsed_ms": 2935, "speech_detected": true,
 "keys": [{"t": 0.512, "key": "3", "prob": 0.91, "uncertain": false, "snr_db": 24.1, "top": [...]}, ...]}
```

這個上傳端點固定執行去人聲。音訊會轉成 44.1 kHz 單聲道，扣除人聲後偵測敲擊，做 250 Hz 高通，再切成 150 ms（峰值前留 25 ms）送進分類模型。音檔可以從打字直接開始。

`thresh_db` 預設約為 10.9 dB，等同敲擊偵測使用的 3.5 倍 RMS 底噪門檻。去人聲或分類模型無法使用時，API 回傳 HTTP 503。WebSocket 使用串流高通濾波，整段去人聲由上傳端點處理。

## 3. 單一按鍵 `POST /api/predict/clip`

`multipart/form-data`，欄位 `file` = 一下按鍵的 wav。0.15 秒、按鍵聲在 0.02 秒處最好；長度不同時，後端會自動找出峰值並裁切。

```json
{"key": "7", "prob": 0.66, "uncertain": false, "top": [...]}
```

## 4. `GET /api/health`

```json
{"status": "ok", "model": "runs/.../best.pt", "labels": ["0","1",...], "device": "cuda",
 "model_sample_rate": 44100, "clip_seconds": 0.15, "low_confidence_threshold": 0.4}
```

## 限制

- 目前的模型只認得 **0～9**，用其他鍵打字時會被歸到最像的數字。
- 模型是用**特定一台筆電、特定麥克風**錄的資料訓練的。換一台電腦或麥克風，準確率可能會明顯下降。
- 打字太快（兩鍵間隔 < 0.18 秒）時，後一下可能會被當成前一下的放開聲而漏掉。
