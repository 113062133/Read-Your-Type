"""Shared filtering and peak detection for recorded keystrokes."""

import numpy as np
from scipy import signal


def highpass_audio(audio, sr, cutoff):
    sos = signal.butter(4, cutoff, 'hp', fs=sr, output='sos')
    return signal.sosfiltfilt(sos, audio)


def rms_envelope(audio, window):
    return np.sqrt(np.convolve(audio ** 2, np.ones(window) / window, mode='same'))


def keystroke_rms(audio, sr):
    return rms_envelope(highpass_audio(audio, sr, 600), max(1, int(sr * 0.0025)))


def detect_keystrokes_adaptive(audio, sr, min_interval_ms=180, snr_threshold=3.5, seq_len=None, fixed_threshold=None):
    """
    高靈敏度按鍵偵測器 (解決小聲按鍵切不到的問題)：
    1. 專門針對偵測通道使用 600Hz 高通濾波，徹底壓平 250~600Hz 的房間/風扇底噪。
    2. 採用 2.5ms 短視窗 RMS (平方均方根) 取代 5ms 線性平均，透過平方放大極短促的輕按尖峰。
    3. 採用動態信噪比 (Adaptive SNR = Envelope / NoiseFloor)，自動適應不同錄音音量。
    """
    rms_env = keystroke_rms(audio, sr)
    raw_floor = float(np.median(rms_env)) + 1e-8
    # 設定最低基準底噪下限 0.00020：當錄音環境極度安靜 (如 0.00007) 時，避免把開頭/結尾微小的滑鼠或呼吸聲誤判為按鍵
    noise_floor = max(raw_floor, 0.00020)
    snr_env = rms_env / noise_floor

    min_dist_samples = int(sr * (min_interval_ms / 1000.0))

    # 若使用者有手動指定絕對 threshold，則用絕對門檻
    if fixed_threshold is not None:
        peaks, _ = signal.find_peaks(rms_env, height=fixed_threshold, distance=min_dist_samples)
        return peaks, rms_env, raw_floor, snr_threshold

    # 預設使用動態 SNR 門檻 (預設 3.5 倍底噪)
    peaks, _ = signal.find_peaks(
        snr_env,
        height=snr_threshold,
        prominence=max(1.5, snr_threshold - 1.0),
        distance=min_dist_samples,
    )

    # 若有指定序列長度 (如 10)，且預設 3.5 倍剛好差一點點，自動在安全範圍微調看是否能對齊 10 的倍數
    used_snr = snr_threshold
    if seq_len and (len(peaks) == 0 or len(peaks) % seq_len != 0):
        for candidate_snr in [3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 3.8, 4.0, 4.5, 5.0, 6.0]:
            cand_peaks, _ = signal.find_peaks(
                snr_env,
                height=candidate_snr,
                prominence=max(1.0, candidate_snr - 0.8),
                distance=min_dist_samples,
            )
            if len(cand_peaks) > 0 and len(cand_peaks) % seq_len == 0:
                print(
                    f"🔧 [自動靈敏度微調] SNR 門檻由 {snr_threshold} 自動微調至 {candidate_snr} (底噪={raw_floor:.5f})，成功對齊序列！"
                )
                peaks = cand_peaks
                used_snr = candidate_snr
                break

    return peaks, rms_env, raw_floor, used_snr
