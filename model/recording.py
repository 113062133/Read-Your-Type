"""Preprocess uploaded recordings before sending the clips to the classifier."""

import sys
from math import log10
from pathlib import Path

import numpy as np

from realtime import CLIP, MODEL_SR, to_model_sr

sys.path.append(str(Path(__file__).resolve().parents[1]))
from scripts.keystroke_audio import detect_keystrokes_adaptive, highpass_audio
from scripts.speech_source_separation import remove_speech


DEFAULT_THRESHOLD_DB = 20 * log10(3.5)
PRE_SAMPLES = int(0.025 * MODEL_SR)
NON_KEY_MIN_PROB = 0.35


def resolve_key_prediction(result):
    if result["key"] != "non_key":
        return result
    top = result["top"]
    if len(top) < 2 or result["prob"] >= NON_KEY_MIN_PROB:
        return None
    best_key = top[1]
    return {**best_key, "top": [best_key, top[0], *top[2:]], "uncertain": True}


def recognize_uploaded_recording(audio, sr, classifier, thresh_db=DEFAULT_THRESHOLD_DB):
    mono = to_model_sr(audio, sr)
    if len(mono) < CLIP:
        mono = np.pad(mono, (0, CLIP - len(mono)))
    residual, speech = remove_speech(mono, MODEL_SR)
    snr_threshold = 10 ** (thresh_db / 20)
    peaks, envelope, floor, _ = detect_keystrokes_adaptive(
        residual, MODEL_SR, snr_threshold=snr_threshold,
    )
    if not len(peaks):
        return [], speech["speech_detected"]

    filtered = highpass_audio(residual, MODEL_SR, 250)
    padded = np.pad(filtered, (PRE_SAMPLES, CLIP - PRE_SAMPLES))
    clips = np.stack([padded[peak:peak + CLIP] for peak in peaks]).astype(np.float32)
    predictions = classifier.predict(clips)
    floor = max(floor, 0.00020)
    keys = [
        dict(
            t=round(int(peak) / MODEL_SR, 3),
            snr_db=round(20 * log10(envelope[peak] / floor), 1),
            **result,
        )
        for peak, result in zip(peaks, predictions)
    ]
    return keys, speech["speech_detected"]
