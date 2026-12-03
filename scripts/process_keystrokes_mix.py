import os
import sys
import csv
import glob
import argparse
import soundfile as sf
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from speech_source_separation import remove_speech


DEFAULT_SEQUENCE = "1234567890"


def is_noise_recording(audio_path, use_speech_removal):
    return not use_speech_removal or "noise" in os.path.basename(audio_path).lower()


def get_next_index_for_key(target_dir, key_char):
    """
    掃描目標資料夾中已存在的 key_<char>_XXX_clean.wav，自動接續編號，避免覆蓋舊檔。
    """
    pattern = os.path.join(target_dir, f"key_{key_char}_*_clean.wav")
    existing = glob.glob(pattern)
    if not existing:
        return 1
    max_idx = 0
    for path in existing:
        fname = os.path.basename(path)
        parts = fname.split("_")
        if len(parts) >= 3 and parts[2].isdigit():
            max_idx = max(max_idx, int(parts[2]))
    return max_idx + 1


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


def save_waveform_plot(audio, filtered, sr, peaks, sequence, base_name, viz_dir, is_error=False):
    """
    儲存波形標記圖（即使報錯不存音檔，也會輸出 ERROR 診斷圖方便查看是哪裡多抓或漏抓）。
    """
    total_duration = len(audio) / sr
    time_axis = np.arange(len(audio)) / sr
    num_peaks = len(peaks)
    seq_len = len(sequence)

    plt.figure(figsize=(15, 4.5), dpi=150)
    plt.plot(time_axis, audio, color='#94a3b8', alpha=0.45, linewidth=0.5, label='Raw Audio')
    plt.plot(time_axis, filtered, color='#0284c7', linewidth=0.7, label='Clean Audio (HP Filtered)')

    if num_peaks > 0:
        peak_times = [p / sr for p in peaks]
        peak_amps = [filtered[p] for p in peaks]
        plt.scatter(peak_times, peak_amps, color='#ef4444', s=28, zorder=5, label=f'Detected Keys ({num_peaks})')

        y_max = max(np.max(np.abs(filtered)), 0.05)
        for idx, pk in enumerate(peaks):
            t_pk = pk / sr
            k_ch = sequence[idx % seq_len]
            plt.axvline(t_pk, color='#ef4444', linestyle=':', alpha=0.4)
            plt.text(
                t_pk,
                y_max * 0.82,
                f"key_{k_ch}\n(#{idx+1})",
                fontsize=7,
                color='#b91c1c',
                fontweight='bold',
                ha='center',
                va='bottom',
            )
        plt.ylim(-y_max * 1.15, y_max * 1.25)

    status_tag = "[ERROR: Count Mismatch]" if is_error else "[OK]"
    plt.title(
        f"{status_tag} Mix Sequence ({sequence}) - Detected {num_peaks} peaks - {base_name}",
        fontsize=11,
        fontweight='bold',
        color='#dc2626' if is_error else '#0f172a',
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.xlim(0, total_duration)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(loc='upper left', fontsize=8)
    plt.tight_layout()

    prefix = "waveform_mix_ERROR_" if is_error else "waveform_mix_"
    viz_out = os.path.join(viz_dir, f"{prefix}{base_name}.png")
    plt.savefig(viz_out)
    plt.close()
    return viz_out


def process_mix_audio(
    audio_path,
    output_base_dir,
    sequence=DEFAULT_SEQUENCE,
    snr_threshold=3.5,
    fixed_threshold=None,
    min_interval_ms=180,
    clip_dur_ms=150,
    pre_ms=25,
    hp_cutoff=250,
    use_speech_removal=True,
    vad_aggressiveness=3,
    speech_subtraction_strength=1.0,
    overwrite_mode=False,
    use_subfolders=False,
    save_plots=True,
    custom_clean_dir_name=None,
    custom_raw_dir_name=None,
):
    """
    依照指定按鍵順序 (預設 1234567890 循環) 自動切分混合錄音檔。
    若切出數量不是 10 (序列長度) 的整數倍，直接報錯且不儲存任何音檔！
    預設自動接續編號 (不覆蓋舊檔)。
    """
    if not os.path.exists(audio_path):
        alt_path = os.path.join(output_base_dir, audio_path.lstrip("/"))
        if os.path.exists(alt_path):
            audio_path = alt_path
        else:
            raise FileNotFoundError(
                f"找不到音檔: {audio_path} (請確認路徑，開頭不需加 /，例如: audio/key_mix_3.wav)"
            )

    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    is_noise_test = is_noise_recording(audio_path, use_speech_removal)

    clean_dir_name = custom_clean_dir_name or ("dataset_noise_mix" if is_noise_test else "dataset_clean_mix")
    raw_dir_name = custom_raw_dir_name or ("dataset_noise_raw_mix" if is_noise_test else "dataset_raw_mix")

    dataset_clean_mix_dir = os.path.join(output_base_dir, clean_dir_name)
    dataset_raw_mix_dir = os.path.join(output_base_dir, raw_dir_name)
    viz_dir = os.path.join(output_base_dir, "visualizations")
    meta_dir = os.path.join(output_base_dir, "metadata")

    os.makedirs(viz_dir, exist_ok=True)

    # 1. 讀取音檔 (雙聲道自動轉單聲道)
    print(f"\n[讀取混合音檔] {audio_path}")
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    original_audio = audio.copy()
    total_duration = len(audio) / sr
    print(f"取樣率: {sr} Hz | 總時長: {total_duration:.2f} 秒 | 對應順序: {sequence}")

    # ClearVoice searches the complete recording for speech, then the extracted
    # speech stem is subtracted to preserve the keyboard/background residual.
    if use_speech_removal:
        audio, speech_info = remove_speech(
            audio,
            sr,
            vad_aggressiveness=vad_aggressiveness,
            subtraction_strength=speech_subtraction_strength,
        )
        if speech_info["speech_detected"]:
            print(
                "🗣️ 已使用 ClearVoice MossFormer2 搜尋並扣除人聲"
            )
        else:
            print("🗣️ 未偵測到人聲，保留原始音訊")

    # 2. 儲存用高通濾波器 (250Hz，保留完整按鍵共鳴供 ML 訓練)
    filtered = highpass_audio(audio, sr, hp_cutoff)

    # 3. 高靈敏度自適應按鍵峰值偵測 (600Hz 偵測濾波 + 2.5ms RMS + 動態 SNR)
    seq_len = len(sequence)
    peaks, rms_env, noise_floor, used_snr = detect_keystrokes_adaptive(
        audio,
        sr,
        min_interval_ms=min_interval_ms,
        snr_threshold=snr_threshold,
        seq_len=seq_len,
        fixed_threshold=fixed_threshold,
    )
    num_peaks = len(peaks)
    print(f"環境高頻底噪: {noise_floor:.5f} | 採用 SNR 門檻: {used_snr:.1f}x | 偵測到 {num_peaks} 個按鍵敲擊聲音！")

    # 嚴格檢查：必須大於 0 且為 10 (序列長度) 的整數倍，否則報錯且不存檔！
    if num_peaks == 0 or (num_peaks % seq_len != 0):
        viz_err = save_waveform_plot(
            original_audio, filtered, sr, peaks, sequence, base_name, viz_dir, is_error=True
        )
        raise ValueError(
            f"\n❌ [切分錯誤，已中止存檔！]\n"
            f"   偵測到的按鍵數量為 {num_peaks}，不是 {seq_len} ('{sequence}') 的整數倍！\n"
            f"   👉 已拒絕寫入任何音檔至 dataset_clean_mix，避免標籤錯位汙染資料集。\n"
            f"   📊 請查看錯誤診斷波形圖確認是哪裡多抓或漏抓: {viz_err}\n"
            f"   💡 調整建議：若漏抓小聲按鍵請調低 --snr (如 --snr 2.5)，若多抓雜音請調高 --snr (如 --snr 4.5)。"
        )

    # 若之前有殘留的 ERROR 圖，成功後自動清除避免混淆
    old_err_plot = os.path.join(viz_dir, f"waveform_mix_ERROR_{base_name}.png")
    if os.path.exists(old_err_plot):
        os.remove(old_err_plot)

    print(f"✨ 數量檢查通過！共偵測到 {num_peaks // seq_len} 輪完整的 '{sequence}' (共 {num_peaks} 鍵)。")

    os.makedirs(dataset_clean_mix_dir, exist_ok=True)
    os.makedirs(dataset_raw_mix_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    # 初始化每個按鍵的計數器 (預設自動接續現有編號，除非指定 --overwrite)
    key_counters = {}
    for ch in set(sequence):
        if not overwrite_mode:
            target_check_dir = (
                os.path.join(dataset_clean_mix_dir, ch) if use_subfolders else dataset_clean_mix_dir
            )
            key_counters[ch] = get_next_index_for_key(target_check_dir, ch)
        else:
            key_counters[ch] = 1

    # 5. 切分每個按鍵為固定長度 (預設 150ms: 峰值前 25ms + 峰值後 125ms)
    pre_samples = int(sr * (pre_ms / 1000.0))
    clip_samples = int(sr * (clip_dur_ms / 1000.0))

    manifest_rows = []
    for idx, pk in enumerate(peaks):
        key_char = sequence[idx % seq_len]
        round_num = (idx // seq_len) + 1
        cur_count = key_counters[key_char]
        key_counters[key_char] += 1

        key_id = f"key_{key_char}_{cur_count:03d}"
        t_peak = pk / sr

        start_samp = max(0, pk - pre_samples)
        end_samp = min(len(audio), start_samp + clip_samples)

        clip_raw = original_audio[start_samp:end_samp]
        clip_clean = filtered[start_samp:end_samp]

        if len(clip_raw) < clip_samples:
            clip_raw = np.pad(clip_raw, (0, clip_samples - len(clip_raw)))
            clip_clean = np.pad(clip_clean, (0, clip_samples - len(clip_clean)))

        raw_fname = f"{key_id}.wav"
        clean_fname = f"{key_id}_clean.wav"

        if use_subfolders:
            out_raw_dir = os.path.join(dataset_raw_mix_dir, key_char)
            out_clean_dir = os.path.join(dataset_clean_mix_dir, key_char)
            os.makedirs(out_raw_dir, exist_ok=True)
            os.makedirs(out_clean_dir, exist_ok=True)
        else:
            out_raw_dir = dataset_raw_mix_dir
            out_clean_dir = dataset_clean_mix_dir

        sf.write(os.path.join(out_raw_dir, raw_fname), clip_raw, sr)
        sf.write(os.path.join(out_clean_dir, clean_fname), clip_clean, sr)

        t_start = start_samp / sr
        t_end = end_samp / sr
        amp_max = np.max(np.abs(clip_clean))
        rms_val = np.sqrt(np.mean(clip_clean**2))

        manifest_rows.append({
            "seq_order": idx + 1,
            "round": round_num,
            "key_id": key_id,
            "label": key_char,
            "source_audio": os.path.basename(audio_path),
            "filename_raw": raw_fname,
            "filename_clean": clean_fname,
            "peak_time_s": f"{t_peak:.4f}",
            "start_time_s": f"{t_start:.4f}",
            "end_time_s": f"{t_end:.4f}",
            "duration_ms": clip_dur_ms,
            "peak_amplitude": f"{amp_max:.5f}",
            "rms_energy": f"{rms_val:.5f}",
        })

    # 6. 產生帶有按鍵標籤的波形確認圖
    if save_plots:
        viz_out = save_waveform_plot(
            original_audio, filtered, sr, peaks, sequence, base_name, viz_dir, is_error=False
        )
        print(f"📊 混合序列波形確認圖已儲存: {viz_out}")

    print(f"✅ 成功依序切出 {num_peaks} 個按鍵音檔 -> {dataset_clean_mix_dir}")
    if manifest_rows:
        print(
            f"   本次產出檔名範圍: {manifest_rows[0]['filename_clean']} ~ "
            f"{manifest_rows[-1]['filename_clean']}"
        )
    else:
        print("   ⚠️ 本次沒有可加入訓練集的乾淨樣本")
    return manifest_rows


def main():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser(
        description="按照固定順序 (預設 1234567890) 切分混合錄音檔並命名為 key_1_..., key_2_... 存入 dataset_clean_mix"
    )
    parser.add_argument(
        "input",
        help="輸入的混合錄音 .wav 檔案路徑，或包含多個混合錄音 .wav 的資料夾路徑 (例如: audio/key_mix_3.wav)",
    )
    parser.add_argument(
        "--sequence",
        "-s",
        type=str,
        default=DEFAULT_SEQUENCE,
        help=f"錄音時敲擊的按鍵順序字串 (預設: '{DEFAULT_SEQUENCE}')",
    )
    parser.add_argument(
        "--snr",
        type=float,
        default=3.5,
        help="動態信噪比門檻倍數 (預設: 3.5 倍底噪，並支援自動微調抓出輕按按鍵)",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=None,
        help="(選用) 強制指定絕對能量門檻值；預設不指定時使用更準確的動態 --snr",
    )
    parser.add_argument(
        "--min-interval",
        type=int,
        default=180,
        help="兩次按鍵之間的最短間隔毫秒數 (預設: 180ms，避免重抓按鍵回彈聲)",
    )
    parser.add_argument(
        "--duration",
        "-d",
        type=int,
        default=150,
        help="每個切出音檔的長度毫秒數 (預設: 150ms)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若加上此參數才會從 001 重新編號並覆蓋舊清單；預設不加時一律自動接續編號 (002, 003...) 絕不覆蓋！",
    )
    parser.add_argument(
        "--subfolder",
        action="store_true",
        help="若加上此參數，會在 dataset_clean_mix 下再依 1/, 2/... 分建立子資料夾 (預設直接存在 dataset_clean_mix/)",
    )
    parser.add_argument(
        "--no-speech-removal",
        action="store_true",
        help="停用 test-time 人聲估計與扣除（預設自動執行）",
    )
    parser.add_argument(
        "--vad-mode",
        type=int,
        choices=(0, 1, 2, 3),
        default=3,
        help="保留供舊指令相容；ClearVoice 會搜尋完整音訊，不再使用 VAD 門檻",
    )
    parser.add_argument(
        "--speech-strength",
        type=float,
        default=1.0,
        help="估計人聲的扣除強度 (預設: 1.0)",
    )
    args = parser.parse_args()

    all_rows = []
    input_path = args.input
    if not os.path.exists(input_path):
        alt_input = os.path.join(project_dir, input_path.lstrip("/"))
        if os.path.exists(alt_input):
            input_path = alt_input

    try:
        if os.path.isdir(input_path):
            wav_files = sorted(glob.glob(os.path.join(input_path, "*.wav")))
            print(f"找到資料夾內的 {len(wav_files)} 個混合 .wav 音檔...")
            processed_groups = set()
            for wf in wav_files:
                group = is_noise_recording(wf, not args.no_speech_removal)
                use_overwrite = args.overwrite and group not in processed_groups
                rows = process_mix_audio(
                    wf,
                    project_dir,
                    sequence=args.sequence,
                    snr_threshold=args.snr,
                    fixed_threshold=args.threshold,
                    min_interval_ms=args.min_interval,
                    clip_dur_ms=args.duration,
                    overwrite_mode=use_overwrite,
                    use_subfolders=args.subfolder,
                    use_speech_removal=not args.no_speech_removal,
                    vad_aggressiveness=args.vad_mode,
                    speech_subtraction_strength=args.speech_strength,
                )
                all_rows.extend(rows)
                processed_groups.add(group)
        else:
            rows = process_mix_audio(
                input_path,
                project_dir,
                sequence=args.sequence,
                snr_threshold=args.snr,
                fixed_threshold=args.threshold,
                min_interval_ms=args.min_interval,
                clip_dur_ms=args.duration,
                overwrite_mode=args.overwrite,
                use_subfolders=args.subfolder,
                use_speech_removal=not args.no_speech_removal,
                vad_aggressiveness=args.vad_mode,
                speech_subtraction_strength=args.speech_strength,
            )
            all_rows.extend(rows)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    if all_rows:
        grouped_rows = {}
        for row in all_rows:
            is_noise = is_noise_recording(row["source_audio"], not args.no_speech_removal)
            manifest_fname = "dataset_manifest_noise_mix.csv" if is_noise else "dataset_manifest_mix.csv"
            grouped_rows.setdefault(manifest_fname, []).append(row)
        for manifest_fname, rows in grouped_rows.items():
            csv_path = os.path.join(project_dir, "metadata", manifest_fname)
            file_exists = os.path.exists(csv_path)
            mode = 'w' if (args.overwrite or not file_exists) else 'a'
            with open(csv_path, mode, newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                if mode == 'w':
                    writer.writeheader()
                writer.writerows(rows)
            print(f"📝 Mix Manifest 清單已更新: {csv_path} (本次新增 {len(rows)} 筆)")


if __name__ == "__main__":
    main()
