"""鍵盤聲音辨識 API（後端）

啟動：
  python -m pip install -r requirements_api.txt
  python api_server.py --model runs/small_dataset_clean_auto_1203_none/best.pt
  → 瀏覽器開 http://localhost:8000 可以直接用麥克風測試（demo 頁）
  → API 文件（自動產生）：http://localhost:8000/docs

給前端的介面：
  GET  /api/health                 服務狀態、模型資訊
  POST /api/predict/clip           上傳一個 0.15 秒的按鍵 wav → 預測
  POST /api/predict/recording      上傳一段錄音 wav → 偵測並預測每一下按鍵
  WS   /ws/stream?sr=44100         即時串流：前端持續送麥克風 PCM，後端每偵測到一下就推送結果
詳細格式見 README_api.md
"""
import argparse
import asyncio
import io
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from realtime import CLIP, MODEL_SR, KeyClassifier, KeystrokeDetector, to_model_sr, hp_envelope
from recording import DEFAULT_THRESHOLD_DB, recognize_uploaded_recording

HERE = Path(__file__).resolve().parent
app = FastAPI(title="Keystroke Acoustic Recognition API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
CLF: KeyClassifier = None
LOW_CONF = 0.4          # 機率低於這個值時標記 uncertain，前端可以顯示成灰色


def read_audio(data: bytes):
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        raise HTTPException(400, "無法讀取音檔：請上傳 wav（PCM）或 flac 格式")
    y = y.mean(1)
    if not len(y) or not np.isfinite(y).all():
        raise HTTPException(400, "音檔是空的或包含無效的取樣值。")
    return y, sr


def require_classifier():
    if CLF is None:
        raise HTTPException(503, "尚未載入鍵盤分類模型。請設定 KEY_MODEL 指向訓練好的 best.pt。")
    return CLF


def with_flags(p):
    p["uncertain"] = p["prob"] < LOW_CONF
    return p


@app.get("/")
def demo_page():
    return FileResponse(HERE / "static" / "demo.html")


@app.get("/api/health")
def health():
    clf = require_classifier()
    return dict(status="ok", model=clf.ckpt_path, labels=clf.labels, device=clf.device,
                model_sample_rate=MODEL_SR, clip_seconds=CLIP / MODEL_SR, low_confidence_threshold=LOW_CONF)


@app.post("/api/predict/clip")
async def predict_clip(file: UploadFile = File(...)):
    """單一按鍵片段（建議 0.15 秒、按鍵聲在 0.02 秒處）。長度不同會自動找峰值裁成 0.15 秒"""
    clf = require_classifier()
    y, sr = read_audio(await file.read())
    y = to_model_sr(y, sr)
    if len(y) != CLIP:
        env = hp_envelope(y, MODEL_SR)
        p = int(np.argmax(env))
        s = min(max(0, p - int(0.02 * MODEL_SR)), max(0, len(y) - CLIP))
        y = np.pad(y[s:s + CLIP], (0, max(0, CLIP - len(y[s:s + CLIP]))))
    res = await asyncio.to_thread(clf.predict, y[None])
    return with_flags(res[0])


@app.post("/api/predict/recording")
async def predict_recording(file: UploadFile = File(...), thresh_db: float = Query(DEFAULT_THRESHOLD_DB, ge=0, le=80)):
    """上傳一段錄音，經 ClearVoice 扣除人聲後，回傳每一下按鍵的時間、預測、top-3 和組合文字。"""
    clf = require_classifier()
    y, sr = read_audio(await file.read())
    t0 = time.perf_counter()
    try:
        keys, speech_detected = await asyncio.to_thread(recognize_uploaded_recording, y, sr, clf, thresh_db)
    except Exception as exc:
        logging.getLogger(__name__).exception("Recording inference failed")
        raise HTTPException(503, "錄音處理失敗。請確認 ClearVoice、去人聲權重和分類模型已正確設定。") from exc
    keys = [with_flags(k) for k in keys]
    return dict(text="".join(k["key"] for k in keys), n_keys=len(keys), keys=keys,
                duration_sec=round(len(y) / sr, 2), elapsed_ms=round((time.perf_counter() - t0) * 1000),
                speech_detected=speech_detected)


@app.websocket("/ws/stream")
async def stream(ws: WebSocket, sr: int = 44100, fmt: str = "f32", thresh_db: float = 15.0):
    """即時串流
    前端 → 後端：binary 訊息，內容是單聲道 PCM（fmt=f32：Float32Array；fmt=i16：Int16Array），取樣率 = sr
    後端 → 前端：JSON 文字訊息
      {"type":"ready", "labels":[...], "sr":44100}
      {"type":"key", "key":"3", "prob":0.82, "uncertain":false, "top":[{"key":"3","prob":0.82},...],
       "t":12.345, "snr_db":21.3, "latency_ms":215}
      {"type":"level", "rms":0.01}      每 0.5 秒一次，可以拿來畫音量條
    """
    if CLF is None:
        await ws.close(code=1013, reason="Keyboard model is not loaded")
        return
    await ws.accept()
    det = KeystrokeDetector(sr, thresh_db=thresh_db)
    await ws.send_text(json.dumps(dict(type="ready", labels=CLF.labels, sr=sr)))
    last_level, acc = time.perf_counter(), []
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is None:
                txt = msg.get("text") or ""
                if txt.strip() == "ping":
                    await ws.send_text(json.dumps(dict(type="pong")))
                continue
            x = (np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0 if fmt == "i16"
                 else np.frombuffer(data, dtype=np.float32))
            recv = time.perf_counter()
            kss = det.feed(x)
            acc.append(float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0)
            if kss:
                preds = await asyncio.to_thread(CLF.predict, np.stack([k.clip for k in kss]))
                for k, p in zip(kss, preds):
                    out = with_flags(dict(type="key", t=round(k.t, 3), snr_db=round(k.snr_db, 1), **p))
                    # 延遲 = 按鍵發生後到推送結果的時間（大約 = 等聲音收齊的 0.2 s + 計算時間）
                    out["latency_ms"] = round((det.n_total / sr - k.t) * 1000 + (time.perf_counter() - recv) * 1000)
                    await ws.send_text(json.dumps(out))
            if time.perf_counter() - last_level > 0.5:
                await ws.send_text(json.dumps(dict(type="level", rms=round(max(acc) if acc else 0.0, 5))))
                last_level, acc = time.perf_counter(), []
    except WebSocketDisconnect:
        pass


def default_model():
    path = HERE / "best.pt"
    if path.is_file():
        return path
    for name in ["small_dataset_clean_auto_1203_none", "small_dataset_clean_mix_none"]:
        p = HERE / "runs" / name / "best.pt"
        if p.is_file():
            return p
    return None


def main():
    global CLF
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("KEY_MODEL"), help="train_cnn.py 存的 best.pt")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    path = Path(a.model) if a.model else default_model()
    if path is not None:
        if not path.is_file():
            raise SystemExit(f"找不到模型：{path}。請用 --model 指定 best.pt 的路徑。")
        CLF = KeyClassifier(path)
        print(f"模型：{path}　labels：{''.join(CLF.labels)}　device：{CLF.device}")
    else:
        print("尚未載入模型。請設定 KEY_MODEL 指向訓練好的 best.pt 後重啟。")
    print(f"Demo 頁：http://localhost:{a.port}　API 文件：http://localhost:{a.port}/docs")
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
