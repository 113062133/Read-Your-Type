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
import logging
import os
import time
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from text_correction import correct_text
from zipfile import BadZipFile

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from key_gate import KeyGate
from realtime import CLIP, MODEL_SR, KeyClassifier, KeystrokeDetector, to_model_sr, hp_envelope
from recording import (
    AUDIOSEP_CLEANING_MODES,
    BufferedRecordingStreamer,
    CLEANING_MODES,
    DEFAULT_KEYBOARD_PROMPT,
    DEFAULT_THRESHOLD_DB,
    recognize_uploaded_recording,
    resolve_gated_key_prediction,
    resolve_key_prediction,
)
from weak_onset import WeakOnsetDetector

HERE = Path(__file__).resolve().parent
app = FastAPI(title="Keystroke Acoustic Recognition API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
CLF: KeyClassifier = None
WEAK_DETECTOR: WeakOnsetDetector = None
KEY_GATE: KeyGate = None
LOW_CONF = 0.4          # 機率低於這個值時標記 uncertain，前端可以顯示成灰色


class CorrectionGuess(BaseModel):
    key: str = Field(min_length=1, max_length=16)
    prob: float = Field(ge=0, le=1, allow_inf_nan=False)


class CorrectionEvent(BaseModel):
    key: str = Field(min_length=1, max_length=16)
    top: list[CorrectionGuess] = Field(min_length=1, max_length=3)


class CorrectionRequest(BaseModel):
    original_text: str = Field(min_length=1, max_length=256)
    events: list[CorrectionEvent] = Field(min_length=1, max_length=256)
    profile: Literal['windows', 'mac'] | None = None


@app.post('/api/correct-text')
def correct_recognized_text(body: CorrectionRequest):
    try:
        return correct_text(body.original_text, [event.model_dump() for event in body.events], body.profile)
    except (FileNotFoundError, ImportError) as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(502, '校正模型輸出無效，原始辨識結果已保留。') from exc


def prepare_pcm(samples: np.ndarray) -> np.ndarray:
    """Convert decoded float32 or signed 16-bit PCM to bounded mono float32."""
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Empty or non-finite PCM")
    if samples.dtype == np.dtype("<i2"):
        samples = samples.astype(np.float32) / 32768.0
    if samples.ndim == 2:
        samples = samples.mean(axis=1, dtype=np.float64).astype(np.float32)
    return np.clip(samples, -1.0, 1.0)


def read_audio(data: bytes):
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        raise HTTPException(400, "無法讀取音檔：請上傳 wav（PCM）或 flac 格式")
    try:
        return prepare_pcm(y), sr
    except ValueError as exc:
        raise HTTPException(400, "音檔是空的或包含無效的取樣值。") from exc


def require_classifier():
    if CLF is None:
        raise HTTPException(503, "尚未載入鍵盤分類模型。請設定 KEY_MODEL 指向訓練好的 best.pt。")
    return CLF


def with_flags(p):
    p["uncertain"] = p.get("uncertain", False) or p["prob"] < LOW_CONF
    return p


@app.get("/")
def demo_page():
    return FileResponse(HERE / "static" / "demo.html")


@app.get("/api/health")
def health():
    clf = require_classifier()
    return dict(status="ok", model=clf.ckpt_path, labels=clf.labels, device=clf.device,
                model_sample_rate=MODEL_SR, clip_seconds=CLIP / MODEL_SR, low_confidence_threshold=LOW_CONF,
                weak_onset_enabled=WEAK_DETECTOR is not None,
                key_gate_enabled=KEY_GATE is not None,
                key_gate_model=KEY_GATE.ckpt_path if KEY_GATE is not None else None)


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
async def predict_recording(
    file: UploadFile = File(...),
    thresh_db: float = Query(DEFAULT_THRESHOLD_DB, ge=0, le=80),
    cleaning: str = Query("clearvoice"),
    prompt: str = Query(DEFAULT_KEYBOARD_PROMPT),
):
    """上傳一段錄音，依所選清理模式（ClearVoice / AudioSep / 原音）處理後，回傳按鍵結果及模型判斷。"""
    if cleaning not in CLEANING_MODES:
        raise HTTPException(400, f"不支援的音訊前處理模式：{cleaning}")
    clean_prompt = (prompt or "").strip()
    if cleaning in AUDIOSEP_CLEANING_MODES and not clean_prompt:
        raise HTTPException(400, "使用 AudioSep 時請輸入非空白的文字提示（例如 keyboard typing）。")
    clf = require_classifier()
    y, sr = read_audio(await file.read())
    t0 = time.perf_counter()
    decisions = []
    try:
        keys, speech_detected = await asyncio.to_thread(
            recognize_uploaded_recording,
            y,
            sr,
            clf,
            thresh_db,
            WEAK_DETECTOR,
            key_gate=KEY_GATE,
            decisions=decisions,
            cleaning=cleaning,
            prompt=clean_prompt,
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("Recording inference failed")
        raise HTTPException(503, "錄音處理失敗。請確認音源分離權重（ClearVoice / AudioSep）和分類模型已正確設定。") from exc
    keys = [with_flags(k) for k in keys]
    payload = dict(
        text="".join(k["key"] for k in keys),
        n_keys=len(keys),
        keys=keys,
        decisions=[with_flags(item) for item in decisions],
        duration_sec=round(len(y) / sr, 2),
        elapsed_ms=round((time.perf_counter() - t0) * 1000),
        speech_detected=speech_detected,
        cleaning=cleaning,
    )
    if cleaning in AUDIOSEP_CLEANING_MODES:
        payload["prompt"] = clean_prompt
    return payload


STREAM_MODES = ("fast", "accurate")


@app.websocket("/ws/stream")
async def stream(
    ws: WebSocket,
    sr: int = 44100,
    fmt: str = "f32",
    thresh_db: float = DEFAULT_THRESHOLD_DB,
    mode: str = "fast",
    cleaning: str = "hybrid_noisy",
    prompt: str = DEFAULT_KEYBOARD_PROMPT,
):
    """接受單聲道 PCM，支援 fast（低延遲 ~0.2s）與 accurate（滑動視窗抗噪 ~2s）雙模式。"""
    clf = CLF
    gate = KEY_GATE
    weak = WEAK_DETECTOR
    if clf is None:
        await ws.close(code=1013, reason="Keyboard model is not loaded")
        return
    clean_prompt = (prompt or "").strip() or DEFAULT_KEYBOARD_PROMPT
    if (
        not 8000 <= sr <= 192000
        or fmt not in {"f32", "i16"}
        or not 0 <= thresh_db <= 80
        or mode not in STREAM_MODES
        or cleaning not in CLEANING_MODES
    ):
        await ws.close(code=1008, reason="Unsupported stream parameters")
        return

    await ws.accept()
    det = KeystrokeDetector(sr, thresh_db=thresh_db, clean_background=gate is not None) if mode == "fast" else None
    buffered = BufferedRecordingStreamer(sr) if mode == "accurate" else None
    await ws.send_json(dict(type="ready", labels=clf.labels, sr=sr, mode=mode))
    last_level, level = time.perf_counter(), 0.0
    dtype = np.dtype("<i2" if fmt == "i16" else "<f4")

    def _predict_fast_batch(clip_batch):
        preds = clf.predict(clip_batch)
        g_probs = gate.predict_proba(clip_batch) if gate is not None else None
        return preds, g_probs

    async def send_fast_decisions(keys, received):
        if not keys:
            return
        clip_batch = np.stack([k.clip for k in keys])
        preds, gate_probs = await asyncio.to_thread(_predict_fast_batch, clip_batch)
        for idx, (key, raw) in enumerate(zip(keys, preds)):
            extra_fields = {}
            if gate_probs is not None:
                g_prob = round(float(gate_probs[idx]), 4)
                extra_fields["gate_prob"] = g_prob
                key_result = resolve_gated_key_prediction(raw) if g_prob >= gate.strong_threshold else None
            else:
                key_result = resolve_key_prediction(raw)
            timing = dict(t=round(key.t, 3), snr_db=round(key.snr_db, 1))
            decision = with_flags(dict(
                **timing, **raw, **extra_fields,
                status="accepted" if key_result else "non_key",
                output_key=key_result["key"] if key_result else None,
            ))
            if key_result is None:
                await ws.send_json(dict(type="decision", **decision))
            else:
                # Keep the key message compatible with the standalone demo.
                latency = (det.n_total / sr - key.t + time.perf_counter() - received) * 1000
                await ws.send_json(with_flags(dict(
                    type="key", **timing, **extra_fields, **key_result,
                    latency_ms=round(latency), decision=decision,
                )))

    async def send_buffered_windows(windows, received):
        for win_audio, win_start, active_start, active_end in windows:
            win_decisions = []
            win_keys, _ = await asyncio.to_thread(
                recognize_uploaded_recording,
                win_audio,
                sr,
                clf,
                thresh_db,
                weak,
                key_gate=gate,
                decisions=win_decisions,
                cleaning=cleaning,
                prompt=clean_prompt,
            )
            for kind, payload, key_dec in buffered.filter_window_results(
                win_keys, win_decisions, win_start, active_start, active_end
            ):
                if kind == "decision":
                    await ws.send_json(dict(type="decision", **with_flags(payload)))
                else:
                    dec_flagged = with_flags(key_dec)
                    latency = (buffered.n_total / sr - payload["t"] + time.perf_counter() - received) * 1000
                    await ws.send_json(with_flags(dict(
                        type="key", **payload, latency_ms=round(latency), decision=dec_flagged,
                    )))

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is None:
                command = (msg.get("text") or "").strip()
                if command == "finish":
                    now = time.perf_counter()
                    if det is not None:
                        await send_fast_decisions(det.finish(), now)
                    else:
                        await send_buffered_windows(buffered.pop_ready_windows(flush=True), now)
                    await ws.send_json(dict(type="done"))
                    await ws.close()
                    break
                if command == "ping":
                    await ws.send_json(dict(type="pong"))
                continue
            if not data:
                continue
            if len(data) % dtype.itemsize or len(data) > sr * dtype.itemsize:
                await ws.close(code=1003, reason="Invalid PCM packet size")
                break
            try:
                x = prepare_pcm(np.frombuffer(data, dtype=dtype))
            except ValueError:
                await ws.close(code=1003, reason="Invalid PCM samples")
                break
            received = time.perf_counter()
            level = max(level, float(np.sqrt(np.mean(x ** 2))))
            if det is not None:
                await send_fast_decisions(det.feed(x), received)
            else:
                buffered.append(x)
                ready_windows = buffered.pop_ready_windows(flush=False)
                if ready_windows:
                    await send_buffered_windows(ready_windows, received)
            if time.perf_counter() - last_level > 0.5:
                await ws.send_json(dict(type="level", rms=round(level, 5)))
                last_level, level = time.perf_counter(), 0.0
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


def default_gate():
    configured = os.environ.get("KEY_GATE_MODEL")
    if configured:
        return Path(configured).expanduser().resolve()
    local_gate = HERE / "key_gate.local.pt"
    return local_gate if local_gate.is_file() else None


def main():
    global CLF, WEAK_DETECTOR, KEY_GATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("KEY_MODEL"), help="train_cnn.py 存的 best.pt")
    ap.add_argument("--gate", default=None, help="二元按鍵驗證模型 key_gate.pt（選填）")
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
    gate_path = Path(a.gate).expanduser().resolve() if a.gate else default_gate()
    if gate_path is not None and gate_path.is_file():
        try:
            KEY_GATE = KeyGate(gate_path)
        except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            logging.getLogger(__name__).warning("無法載入二元 KeyGate 權重 %s：%s", gate_path, exc)
        else:
            print(f"二元按鍵驗證 Gate：{gate_path} (strong={KEY_GATE.strong_threshold}, weak={KEY_GATE.threshold})")
    weak_path = HERE.parent / "making_data" / "weak_onset.local.npz"
    if weak_path.is_file():
        try:
            WEAK_DETECTOR = WeakOnsetDetector.load(weak_path)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
            logging.getLogger(__name__).warning("無法載入輕按偵測權重 %s：%s", weak_path, exc)
        else:
            print(f"輕按偵測：{weak_path}")
    print(f"Demo 頁：http://localhost:{a.port}　API 文件：http://localhost:{a.port}/docs")
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
