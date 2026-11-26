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


def get_next_index(target_dir, key_prefix):
    """
    掃描目標資料夾中已存在的 <key_prefix>XXX_clean.wav，自動接續編號，避免覆蓋舊檔。
    """
    pattern = os.path.join(target_dir, f"{key_prefix}*_clean.wav")
    existing = glob.glob(pattern)
    if not existing:
        return 1
    max_idx = 0
    for path in existing:
        fname = os.path.basename(path)
        # 移除 prefix 與 _clean.wav 後取出數字編號
        rem = fname[len(key_prefix):]
        num_str = rem.split("_")[0]
        if num_str.isdigit():
            max_idx = max(max_idx, int(num_str))
    return max_idx + 1


def process_single_audio(
    audio_path,
    output_base_dir,
    label=None,
    prefix=None,
    threshold=0.0035,
    min_interval_ms=120,
    clip_dur_ms=150,
    pre_ms=25,
    hp_cutoff=250,
    overwrite_mode=False,
    save_plots=True,
):
    """
    自動切分單一鍵盤錄音檔，預設自動接續編號 (不覆蓋舊檔)，輸出切好的按鍵音檔、CSV 清單與波形圖。
    """
    if not os.path.exists(audio_path):
        alt_path = os.path.join(output_base_dir, audio_path.lstrip("/"))
        if os.path.exists(alt_path):
            audio_path = alt_path
        else:
            raise FileNotFoundError(
                f"找不到音檔: {audio_path} (請確認路徑，開頭不需加 /，例如: audio/key_1_raw.wav)"
            )

    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    tag = label if label else (prefix if prefix else base_name)

    if label:
        dataset_raw_dir = os.path.join(output_base_dir, "dataset_raw", str(label))
        dataset_clean_dir = os.path.join(output_base_dir, "dataset_clean", str(label))
    else:
        dataset_raw_dir = os.path.join(output_base_dir, "dataset_raw")
        dataset_clean_dir = os.path.join(output_base_dir, "dataset_clean")

    viz_dir = os.path.join(output_base_dir, "visualizations")
    meta_dir = os.path.join(output_base_dir, "metadata")

    os.makedirs(dataset_raw_dir, exist_ok=True)
    os.makedirs(dataset_clean_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    # 1. 讀取音檔 (若為雙聲道自動轉單聲道)
    print(f"\n[讀取音檔] {audio_path}")
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    total_duration = len(audio) / sr
    print(f"取樣率: {sr} Hz | 總時長: {total_duration:.2f} 秒")

    # 2. 高通濾波器 (濾除 60Hz/120Hz 電源底噪與桌面低頻震動)
    sos = signal.butter(4, hp_cutoff, 'hp', fs=sr, output='sos')
    filtered = signal.sosfiltfilt(sos, audio)

    # 3. 計算 5ms 能量包絡線 (Energy Envelope)
    win = int(sr * 0.005)
    envelope = np.convolve(np.abs(filtered), np.ones(win) / win, mode='same')

    # 4. 偵測按鍵峰值 (Onset / Peak Detection)
    min_dist_samples = int(sr * (min_interval_ms / 1000.0))
    peaks, _ = signal.find_peaks(envelope, height=threshold, distance=min_dist_samples)
    print(f"偵測到 {len(peaks)} 個按鍵敲擊聲音！")

    if len(peaks) == 0:
        print("⚠️ 未偵測到按鍵，請嘗試調低 --threshold (例如 0.0015)")
        return []

    # 5. 切分每個按鍵為固定長度 (預設 150ms: 峰值前 25ms + 峰值後 125ms)
    pre_samples = int(sr * (pre_ms / 1000.0))
    clip_samples = int(sr * (clip_dur_ms / 1000.0))

    key_prefix = f"{tag}_" if (label or prefix) else "keystroke_"
    start_idx = 1 if overwrite_mode else get_next_index(dataset_clean_dir, key_prefix)

    manifest_rows = []
    for idx, pk in enumerate(peaks):
        cur_num = start_idx + idx
        key_id = f"{key_prefix}{cur_num:03d}"
        t_peak = pk / sr

        start_samp = max(0, pk - pre_samples)
        end_samp = min(len(audio), start_samp + clip_samples)

        clip_raw = audio[start_samp:end_samp]
        clip_clean = filtered[start_samp:end_samp]

        if len(clip_raw) < clip_samples:
            clip_raw = np.pad(clip_raw, (0, clip_samples - len(clip_raw)))
            clip_clean = np.pad(clip_clean, (0, clip_samples - len(clip_clean)))

        raw_fname = f"{key_id}.wav"
        clean_fname = f"{key_id}_clean.wav"

        sf.write(os.path.join(dataset_raw_dir, raw_fname), clip_raw, sr)
        sf.write(os.path.join(dataset_clean_dir, clean_fname), clip_clean, sr)

        t_start = start_samp / sr
        t_end = end_samp / sr
        amp_max = np.max(np.abs(clip_clean))
        rms_val = np.sqrt(np.mean(clip_clean**2))

        manifest_rows.append({
            "key_id": key_id,
            "label": label if label is not None else "",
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

    # 6. 產生波形確認圖
    if save_plots:
        time_axis = np.arange(len(audio)) / sr
        plt.figure(figsize=(14, 4), dpi=150)
        plt.plot(time_axis, audio, color='#94a3b8', alpha=0.5, linewidth=0.5, label='Raw Audio')
        plt.plot(time_axis, filtered, color='#0284c7', linewidth=0.7, label='Clean Audio (HP Filtered)')
        peak_times = [p / sr for p in peaks]
        peak_amps = [filtered[p] for p in peaks]
        plt.scatter(peak_times, peak_amps, color='#ef4444', s=25, zorder=5, label=f'Detected Keystrokes ({len(peaks)})')
        plt.title(f"Waveform & Detected Keystrokes - {os.path.basename(audio_path)}", fontsize=11, fontweight='bold')
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.xlim(0, total_duration)
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend(loc='upper left', fontsize=8)
        plt.tight_layout()
        viz_out = os.path.join(viz_dir, f"waveform_{base_name}.png")
        plt.savefig(viz_out)
        plt.close()
        print(f"📊 波形標記圖已儲存: {viz_out}")

    print(
        f"✅ 成功切出 {len(peaks)} 個按鍵音檔 ({manifest_rows[0]['filename_clean']} ~ {manifest_rows[-1]['filename_clean']}) -> {dataset_clean_dir}"
    )
    return manifest_rows


def main():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_audio = os.path.join(project_dir, "audio/recording.wav")

    parser = argparse.ArgumentParser(description="鍵盤敲擊聲音自動切分工具 (預設自動接續編號 Append，不覆蓋舊檔)")
    parser.add_argument(
        "input",
        nargs="?",
        default=default_audio,
        help="輸入的原始 .wav 音檔路徑，或是包含多個 .wav 的資料夾路徑",
    )
    parser.add_argument("--label", "-l", type=str, default=None, help="這段音檔對應的按鍵標籤 (例如: a, Enter, 5)")
    parser.add_argument("--threshold", "-t", type=float, default=0.0035, help="偵測按鍵的能量門檻值 (預設: 0.0035)")
    parser.add_argument("--min-interval", type=int, default=120, help="兩次按鍵之間的最短間隔毫秒數 (預設: 120ms)")
    parser.add_argument("--duration", "-d", type=int, default=150, help="每個切出音檔的長度毫秒數 (預設: 150ms)")
    parser.add_argument("--overwrite", action="store_true", help="從 001 重新編號並覆蓋 CSV (預設不加時一律自動 Append)")
    args = parser.parse_args()

    all_rows = []
    if os.path.isdir(args.input):
        wav_files = sorted(glob.glob(os.path.join(args.input, "*.wav")))
        print(f"找到資料夾內的 {len(wav_files)} 個 .wav 音檔...")
        for idx, wf in enumerate(wav_files):
            auto_label = args.label if args.label else os.path.splitext(os.path.basename(wf))[0]
            rows = process_single_audio(
                wf,
                project_dir,
                label=auto_label,
                threshold=args.threshold,
                min_interval_ms=args.min_interval,
                clip_dur_ms=args.duration,
                overwrite_mode=(args.overwrite and idx == 0),
            )
            all_rows.extend(rows)
    else:
        rows = process_single_audio(
            args.input,
            project_dir,
            label=args.label,
            threshold=args.threshold,
            min_interval_ms=args.min_interval,
            clip_dur_ms=args.duration,
            overwrite_mode=args.overwrite,
        )
        all_rows.extend(rows)

    if all_rows:
        csv_path = os.path.join(project_dir, "metadata/dataset_manifest.csv")
        file_exists = os.path.exists(csv_path)
        mode = 'w' if (args.overwrite or not file_exists) else 'a'
        with open(csv_path, mode, newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            if mode == 'w':
                writer.writeheader()
            writer.writerows(all_rows)
        print(f"📝 Manifest 清單已更新 (Append): {csv_path} (本次新增 {len(all_rows)} 筆)")


if __name__ == "__main__":
    main()
