"""Offline, aggregate-only audit of the four labelled recordings in Table 2."""

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch


DATA = Path(__file__).resolve().parents[1] / "making_data"
RUN = DATA / "model_runs/light-head-and-onset-20261208-223749"
GROUPS = {
    "normal": {"session-20261207-230323-693d7e1e18": 135, "session-20261207-230428-12eb6fe387": 119},
    "light": {"session-20261208-223058-7d8e6d0900": 163, "session-20261208-223206-6d03a40d5e": 72},
}
TOLERANCE_MS = 35
REJECTIONS = ("non_key", "low_key_confidence", "nearby_key")


def audit_dataset(root):
    """Compare the flat directory, provenance manifest and legacy scanner."""
    from data_index import scan

    directory = root / "dataset_clean_auto"
    with (root / "metadata/dataset_manifest_auto.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    listed = {r["filename_clean"] for r in rows}
    files = {p.name for p in directory.glob("*.wav")}
    held_out = {s + ".wav" for group in GROUPS.values() for s in group}
    test_files = {r["filename_clean"] for r in rows if r["source_audio"] in held_out}
    items, ignored = scan(directory)
    scanned = {item["path"].name for item in items}
    return {
        "files": len(files),
        "manifest_sources": len({r["source_audio"] for r in rows}),
        "unlisted": len(files - listed),
        "missing": len(listed - files),
        "held_out_clips_in_directory": len(files & test_files),
        "held_out_clips_in_legacy_scan": len(scanned & test_files),
        "legacy_scan_ignored": len(ignored),
        "legacy_scan_classes": len({item["key"] for item in items}),
        "legacy_scan_sessions": len({(item["user"], item["session"]) for item in items}),
    }


def score(events, decisions):
    """Match final emissions first, then explain misses using nearby rejections.

    Same closest-first, one-to-one rule as the historical benchmark. Never use
    the reference label to break a tie or change a prediction.
    """
    remaining = set(range(len(events)))
    counts = Counter(events=len(events), decisions=len(decisions))
    for item in decisions:
        if item["status"] not in ("accepted", *REJECTIONS):
            raise ValueError("Unknown decision status")
        if (item["status"] == "accepted") != (item["output_key"] is not None):
            raise ValueError("Inconsistent output and decision status")

    for accepted in (True, False):
        available = {j for j, d in enumerate(decisions) if (d["status"] == "accepted") == accepted}
        pairs = []
        for i in remaining:
            for j in available:
                dt = abs(events[i][0] - decisions[j]["t"])
                if dt <= TOLERANCE_MS / 1000 + 1e-12:
                    pairs.append((dt, i, j))
        for _, i, j in sorted(pairs):
            if i not in remaining or j not in available:
                continue
            remaining.remove(i)
            available.remove(j)
            d = decisions[j]
            if accepted:
                counts["correct" if events[i][1] == d["output_key"] else "wrong"] += 1
            else:
                counts[d["status"]] += 1
        if accepted:
            counts["extra"] = len(available)
            counts["missed"] = len(remaining)
    counts["no_match"] = len(remaining)
    return counts


def metrics(counts):
    matched = counts["correct"] + counts["wrong"]
    total = counts["events"]
    return {
        **{k: counts[k] for k in ("events", "decisions", "correct", "wrong", "extra", "missed",
                                  "no_match", *REJECTIONS)},
        "event_recall": matched / total if total else None,
        "accuracy_on_matched": counts["correct"] / matched if matched else None,
        "correct_recall": counts["correct"] / total if total else None,
    }


def stream_counts(client, audio, sr, events, *, seconds=None):
    with client.websocket_connect(f"/ws/stream?sr={sr}&fmt=f32") as socket:
        if socket.receive_json()["type"] != "ready":
            raise RuntimeError("Stream did not start")
        for start in range(0, len(audio), 1024):
            socket.send_bytes(audio[start:start + 1024].astype("<f4").tobytes())
        socket.send_text("finish")
        decisions = []
        while True:
            msg = socket.receive_json()
            if msg["type"] == "done":
                if seconds is not None:
                    # Same complete one-second windows as the activity benchmark.
                    for d in decisions:
                        if 0 <= d["t"] < len(seconds):
                            row = seconds[int(d["t"])]
                            row[0] += 1
                            row[1] += int(d["status"] == "accepted")
                return score(events, decisions)
            if msg["type"] == "key":
                decisions.append(msg["decision"])
            elif msg["type"] == "decision":
                decisions.append(msg)
            elif msg["type"] != "level":
                raise RuntimeError("Unexpected stream message")


def upload_counts(client, wav, events):
    response = client.post("/api/predict/recording", files={"file": ("test.wav", wav, "audio/wav")})
    response.raise_for_status()
    return score(events, response.json()["decisions"])


def with_white_noise(audio, session):
    """Fixed stress control shared by both benchmarks, relative to whole-file RMS."""
    import numpy as np
    rng = np.random.default_rng(int(session.split("-")[2]))
    return audio + rng.normal(0, np.sqrt(np.mean(audio ** 2)), len(audio))


def audit_group(client, sessions, labels):
    import recording
    import soundfile as sf
    from scipy.signal import resample_poly

    modes = ("stream", "stream_48k", "stream_white_noise", "upload", "upload_no_speech_removal")
    totals = {name: Counter() for name in modes}
    excluded = 0
    for session, expected in sessions.items():
        print(f"Checking {session}", file=sys.stderr, flush=True)
        path, = (DATA / "recordings").glob(f"*/{session}")
        audio, sr = sf.read(path / "audio.wav", dtype="float32")
        with (path / "events.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        events = sorted((int(row["sample"]) / sr, row["key"]) for row in rows if row["key"] in labels)
        if sr != 44100 or audio.ndim != 1 or len(events) != expected:
            raise ValueError(f"Unexpected audio or reference set for {session}")
        excluded += len(rows) - len(events)
        totals["stream"].update(stream_counts(client, audio, sr, events))
        totals["stream_48k"].update(stream_counts(client, resample_poly(audio, 160, 147), 48000, events))
        # Synthetic stress control only. The reference level is whole-file RMS,
        # including pauses, not the SNR of individual keystrokes.
        totals["stream_white_noise"].update(stream_counts(client, with_white_noise(audio, session), sr, events))
        wav = (path / "audio.wav").read_bytes()
        totals["upload"].update(upload_counts(client, wav, events))
        with patch.object(recording, "remove_speech", lambda x, sr: (x, {"speech_detected": False})):
            totals["upload_no_speech_removal"].update(upload_counts(client, wav, events))
    return {"excluded": excluded, **{name: metrics(counts) for name, counts in totals.items()}}


def main():
    from contextlib import redirect_stdout
    from fastapi.testclient import TestClient
    import random
    import numpy as np
    import torch
    import api_server

    checkpoint = RUN / "best.pt"
    detector = RUN / "weak_onset.npz"
    speech = DATA / "checkpoints/MossFormer2_SE_48K/last_best_checkpoint"
    if not speech.is_file() or not (speech.parent / speech.read_text().splitlines()[0]).is_file():
        raise SystemExit("Missing local speech weights. This audit requires the existing local checkpoints.")
    # Seed only the standalone audit, including stochastic speech preprocessing.
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    report = {"seed": seed, "tolerance_ms": TOLERANCE_MS, "dataset": audit_dataset(DATA), "sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (checkpoint, detector)
    }}
    # ClearVoice resolves the cached weights relative to its working directory.
    with redirect_stdout(sys.stderr):
        os.chdir(DATA)
        api_server.CLF = api_server.KeyClassifier(checkpoint, device="cpu")
        api_server.WEAK_DETECTOR = api_server.WeakOnsetDetector.load(detector)
        labels = set(api_server.CLF.labels) - {"non_key"}
        with TestClient(api_server.app) as client:
            for group, sessions in GROUPS.items():
                report[group] = audit_group(client, sessions, labels)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
