"""Preprocess uploaded recordings before sending the clips to the binary gate and 39-key classifier."""

from __future__ import annotations

import sys
from math import log10
from pathlib import Path

import numpy as np

from realtime import CLIP, MODEL_SR, RECORDING_PRE_SAMPLES as PRE_SAMPLES, to_model_sr

sys.path.append(str(Path(__file__).resolve().parents[1]))
from scripts.audio_cleaning import reduce_background_sliding
from scripts.audiosep_separation import DEFAULT_KEYBOARD_PROMPT, extract_target_audio
from scripts.keystroke_audio import detect_keystrokes_adaptive, highpass_audio, rms_envelope
from scripts.speech_source_separation import remove_speech


DEFAULT_THRESHOLD_DB = 20 * log10(3.5)
NON_KEY_MIN_PROB = 0.35
CLEANING_MODES = (
    "hybrid_noisy",
    "clearvoice",
    "audiosep_detect",
    "audiosep",
    "clearvoice_audiosep",
    "none",
)
AUDIOSEP_CLEANING_MODES = ("hybrid_noisy", "audiosep", "audiosep_detect", "clearvoice_audiosep")


def resolve_key_prediction(result):
    if result["key"] != "non_key":
        return result
    top = result["top"]
    if len(top) < 2 or result["prob"] >= NON_KEY_MIN_PROB:
        return None
    best_key = top[1]
    return {**best_key, "top": [best_key, top[0], *top[2:]], "uncertain": True}


def resolve_gated_key_prediction(result):
    """When the dedicated binary KeyGate already accepted a clip, ensure a genuine key is returned."""
    if result["key"] != "non_key":
        return result
    top = result.get("top") or []
    for candidate in top:
        if candidate["key"] != "non_key":
            rest = [item for item in top if item is not candidate]
            return {**candidate, "top": [candidate, *rest], "uncertain": candidate["prob"] < 0.4}
    return None


def reject_sustained_noise(peaks, envelope, audio, sr):
    """Drop sustained low-band peaks with a weak rise above their surroundings."""
    upper_band = rms_envelope(highpass_audio(audio, sr, 2000), int(0.0025 * sr))
    context_start, context_end = int(0.085 * sr), int(0.010 * sr)
    before, after = int(0.008 * sr), int(0.012 * sr)
    sustained_samples = int(0.009 * sr)
    accepted = []

    for peak in peaks:
        level = envelope[peak]
        context = envelope[max(0, peak - context_start):max(0, peak - context_end)]
        around = envelope[max(0, peak - before):peak + after]
        # Keep compact or broadband clicks even if they have low absolute energy.
        if (upper_band[peak] < 0.25 * level
                and np.count_nonzero(around > 0.45 * level) >= sustained_samples
                and len(context) >= int(0.020 * sr)
                and level < 3 * np.percentile(context, 90)):
            continue
        accepted.append(peak)

    return accepted


def recognize_uploaded_recording(
    audio,
    sr,
    classifier,
    thresh_db=DEFAULT_THRESHOLD_DB,
    weak_detector=None,
    *,
    key_gate=None,
    decisions=None,
    cleaning="clearvoice",
    prompt=DEFAULT_KEYBOARD_PROMPT,
):
    if cleaning not in CLEANING_MODES:
        raise ValueError(f"Unsupported cleaning mode: {cleaning}")
    mono = to_model_sr(audio, sr)
    if len(mono) < CLIP:
        mono = np.pad(mono, (0, CLIP - len(mono)))

    apply_sliding_clean = key_gate is not None
    if cleaning == "hybrid_noisy":
        # Adaptive hybrid noisy pipeline:
        #   1) ClearVoice removes overlapping human speech at full 44.1 kHz bandwidth.
        #   2) Sliding STFT background reduction cleans steady/slowly varying ambient noise at 44.1 kHz.
        #   3) Only invoke AudioSep to assist peak detection when ambient background floor remains noisy;
        #      in quiet rooms, detect directly on the 44.1 kHz cleaned track so faint light presses stay intact!
        residual, speech = remove_speech(mono, MODEL_SR)
        residual_f32 = np.asarray(residual, dtype=np.float32)
        cleaned_44k = reduce_background_sliding(residual_f32, sr=MODEL_SR)
        clip_audio = cleaned_44k
        apply_sliding_clean = False  # already applied above
        speech_detected = speech["speech_detected"]

        _, _, raw_floor, _ = detect_keystrokes_adaptive(
            residual_f32, MODEL_SR, snr_threshold=10 ** (thresh_db / 20)
        )
        if raw_floor >= 0.00042:
            extracted, _ = extract_target_audio(residual_f32, MODEL_SR, prompt=prompt)
            detection_audio = extracted
        else:
            detection_audio = cleaned_44k
    elif cleaning == "clearvoice":
        residual, speech = remove_speech(mono, MODEL_SR)
        detection_audio = clip_audio = np.asarray(residual, dtype=np.float32)
        speech_detected = speech["speech_detected"]
    elif cleaning == "audiosep":
        extracted, _ = extract_target_audio(mono, MODEL_SR, prompt=prompt)
        detection_audio = clip_audio = extracted
        speech_detected = False
        apply_sliding_clean = False
    elif cleaning == "audiosep_detect":
        extracted, _ = extract_target_audio(mono, MODEL_SR, prompt=prompt)
        detection_audio = extracted
        clip_audio = mono
        speech_detected = False
    elif cleaning == "clearvoice_audiosep":
        residual, speech = remove_speech(mono, MODEL_SR)
        extracted, _ = extract_target_audio(np.asarray(residual, dtype=np.float32), MODEL_SR, prompt=prompt)
        detection_audio = clip_audio = extracted
        speech_detected = speech["speech_detected"]
        apply_sliding_clean = False
    else:
        detection_audio = clip_audio = mono
        speech_detected = False

    snr_threshold = 10 ** (thresh_db / 20)
    strong_peaks, envelope, floor, _ = detect_keystrokes_adaptive(
        detection_audio, MODEL_SR, snr_threshold=snr_threshold,
    )
    if len(strong_peaks):
        strong_peaks = reject_sustained_noise(strong_peaks, envelope, detection_audio, MODEL_SR)
    strong_peaks = set(strong_peaks)
    first_pass = strong_peaks.copy()
    candidate_scores = {}
    retry_peaks = []
    if weak_detector is not None and thresh_db == DEFAULT_THRESHOLD_DB:
        candidates, scores = weak_detector.candidates(detection_audio, MODEL_SR, envelope)
        if len(candidates):
            candidate_scores = dict(zip(candidates, scores))
            eligible = set(reject_sustained_noise(candidates, envelope, detection_audio, MODEL_SR))
            initial = weak_detector.select(candidates, scores, strong_peaks, MODEL_SR)
            first_pass.update(peak for peak in initial if peak in eligible)
            retry_peaks = sorted(eligible - first_pass)
    peaks = sorted(first_pass | set(retry_peaks))
    if not len(peaks):
        return [], speech_detected

    prepared_clip_audio = reduce_background_sliding(clip_audio, sr=MODEL_SR) if apply_sliding_clean else clip_audio
    filtered = highpass_audio(prepared_clip_audio, MODEL_SR, 250)
    padded = np.pad(filtered, (PRE_SAMPLES, CLIP - PRE_SAMPLES))
    clips = np.stack([padded[peak:peak + CLIP] for peak in peaks]).astype(np.float32)

    gate_probs = None
    if key_gate is not None:
        gate_probs = key_gate.predict_proba(clips)

    predictions = classifier.predict(clips)
    recognized = {}
    rejected = {}
    gate_prob_map = {}

    for idx, (peak, raw) in enumerate(zip(peaks, predictions)):
        if gate_probs is not None:
            g_prob = float(gate_probs[idx])
            gate_prob_map[peak] = round(g_prob, 4)
            gate_cutoff = key_gate.strong_threshold if peak in strong_peaks else key_gate.threshold
            if g_prob < gate_cutoff:
                rejected[peak] = "non_key"
                continue
            result = resolve_gated_key_prediction(raw)
        else:
            result = resolve_key_prediction(raw)

        if result is None:
            rejected[peak] = "non_key"
            continue
        if weak_detector is not None and peak not in strong_peaks and result["prob"] < weak_detector.key_threshold:
            rejected[peak] = "low_key_confidence"
            continue
        recognized[peak] = result

    accepted = first_pass.intersection(recognized)
    # Only emitted keys reserve time in the retry. Rejected peaks can no longer hide a nearby press.
    retry = np.asarray([peak for peak in retry_peaks if peak in recognized], dtype=np.int64)
    if len(retry):
        scores = np.asarray([candidate_scores[peak] for peak in retry])
        accepted.update(weak_detector.select(retry, scores, accepted, MODEL_SR))

    floor = max(floor, 0.00020)
    if decisions is not None:
        for peak, result in zip(peaks, predictions):
            output_key = recognized[peak]["key"] if peak in accepted else None
            entry = dict(
                t=round(int(peak) / MODEL_SR, 3),
                **result,
                status="accepted" if output_key is not None else rejected.get(peak, "nearby_key"),
                output_key=output_key,
            )
            if peak in gate_prob_map:
                entry["gate_prob"] = gate_prob_map[peak]
            decisions.append(entry)

    keys = [dict(
        t=round(int(peak) / MODEL_SR, 3),
        snr_db=round(20 * log10(envelope[peak] / floor), 1),
        **({"gate_prob": gate_prob_map[peak]} if peak in gate_prob_map else {}),
        **recognized[peak],
    ) for peak in sorted(accepted)]
    return keys, speech_detected


class BufferedRecordingStreamer:
    """Sliding-window streaming wrapper that runs recording-grade separation + KeyGate with ~1.8s latency."""

    def __init__(
        self,
        sr: int,
        *,
        stride_sec: float = 1.2,
        left_context_sec: float = 0.8,
        right_context_sec: float = 0.6,
        min_key_gap_sec: float = 0.14,
        min_decision_gap_sec: float = 0.08,
    ):
        self.sr = int(sr)
        self.stride = max(1, round(stride_sec * self.sr))
        self.left_ctx = max(0, round(left_context_sec * self.sr))
        self.right_ctx = max(1, round(right_context_sec * self.sr))
        self.min_key_gap = float(min_key_gap_sec)
        self.min_decision_gap = float(min_decision_gap_sec)
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0
        self.n_total = 0
        self.processed_until = 0
        self.last_key_t = -1e9
        self.last_decision_t = -1e9

    def append(self, samples: np.ndarray) -> None:
        chunk = np.asarray(samples, dtype=np.float32).ravel()
        if not len(chunk):
            return
        self.buf = np.concatenate([self.buf, chunk])
        self.n_total += len(chunk)

    def pop_ready_windows(self, *, flush: bool = False) -> list[tuple[np.ndarray, float, float, float]]:
        """Return list of `(window_audio, win_start_sec, active_start_sec, active_end_sec)`."""
        windows = []
        while self.n_total >= self.processed_until + self.stride + self.right_ctx:
            active_start = self.processed_until
            active_end = active_start + self.stride
            win_start = max(self.buf_start, active_start - self.left_ctx)
            win_end = min(self.n_total, active_end + self.right_ctx)
            audio = self.buf[win_start - self.buf_start : win_end - self.buf_start].copy()
            windows.append((audio, win_start / self.sr, active_start / self.sr, active_end / self.sr))
            self.processed_until = active_end

        if flush and self.n_total > self.processed_until:
            active_start = self.processed_until
            active_end = self.n_total
            win_start = max(self.buf_start, active_start - self.left_ctx)
            win_end = self.n_total
            audio = self.buf[win_start - self.buf_start : win_end - self.buf_start].copy()
            min_len = max(CLIP, round(0.6 * self.sr))
            if len(audio) < min_len:
                audio = np.pad(audio, (0, min_len - len(audio)))
            windows.append((audio, win_start / self.sr, active_start / self.sr, active_end / self.sr + 0.05))
            self.processed_until = self.n_total

        keep_from = max(0, self.processed_until - self.left_ctx - round(0.2 * self.sr))
        drop = max(0, keep_from - self.buf_start)
        if drop > 0:
            self.buf = self.buf[drop:]
            self.buf_start += drop
        return windows

    def filter_window_results(
        self,
        keys: list[dict],
        decisions: list[dict],
        win_start_sec: float,
        active_start_sec: float,
        active_end_sec: float,
    ) -> list[tuple[str, dict, dict | None]]:
        """Shift timestamps to stream time and deduplicate boundary overlaps.

        Returns ordered list of `(kind, payload, decision_for_key)` where `kind` is `'key'` or `'decision'`.
        """
        key_by_local_t = {round(float(k["t"]), 3): k for k in keys}
        events = []
        lower_bound = max(0.0, active_start_sec - 0.03)

        for dec in decisions:
            local_t = round(float(dec["t"]), 3)
            global_t = round(win_start_sec + local_t, 3)
            if not (lower_bound <= global_t < active_end_sec):
                continue
            shifted_dec = {**dec, "t": global_t}
            if dec.get("status") == "accepted" and local_t in key_by_local_t:
                if global_t - self.last_key_t < self.min_key_gap:
                    continue
                self.last_key_t = global_t
                self.last_decision_t = max(self.last_decision_t, global_t)
                shifted_key = {**key_by_local_t[local_t], "t": global_t}
                events.append(("key", shifted_key, shifted_dec))
            else:
                if abs(global_t - self.last_key_t) < self.min_key_gap:
                    continue
                if global_t - self.last_decision_t < self.min_decision_gap:
                    continue
                self.last_decision_t = global_t
                events.append(("decision", shifted_dec, None))
        return events
