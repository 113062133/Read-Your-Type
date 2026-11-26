"""
keyboard_dataset.py
-------------------
Utility dataset loader for Machine Learning Keystroke Acoustic Classification.
Provides:
1. NumpyKeystrokeDataset: returns numpy arrays (raw audio or STFT/Mel-spectrograms)
2. PyTorch KeystrokeDataset (compatible with torch.utils.data.DataLoader)
"""

import os
import csv
import numpy as np
import soundfile as sf
from scipy import signal

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class KeystrokeAudioDataset:
    def __init__(self, data_dir=os.path.join(PROJECT_ROOT, "dataset_clean_mix"),
                 manifest_path=os.path.join(PROJECT_ROOT, "metadata/dataset_manifest_mix.csv"),
                 normalize=True,
                 transform=None):
        self.data_dir = data_dir
        self.normalize = normalize
        self.records = []
        with open(manifest_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.records.append(row)
        self.transform = transform
        
    def __len__(self):
        return len(self.records)
        
    def __getitem__(self, idx):
        item = self.records[idx]
        file_path = os.path.join(self.data_dir, item["filename_clean"])
        audio, sr = sf.read(file_path)
        
        # Peak Normalization: 消除不同錄音批次或擊鍵力道的「大小聲差異」，保留純粹頻率與波形結構特徵
        if self.normalize:
            peak = np.max(np.abs(audio))
            if peak > 1e-6:
                audio = audio / peak
        
        # Audio is fixed 150ms @ 44.1kHz -> exactly 6615 samples
        if self.transform is not None:
            features = self.transform(audio, sr)
            return features, item
        return audio, item

def extract_melspectrogram_numpy(audio, sr=44100, n_mels=64, n_fft=512, hop_length=128):
    """
    Computes log Mel-filterbank spectrogram using pure scipy/numpy
    Suitable for 2D-CNN / ResNet input without heavy external dependencies.
    """
    # 1. Compute STFT
    frequencies, times, Zxx = signal.stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft-hop_length)
    power_spec = np.abs(Zxx) ** 2
    
    # 2. Simple linear-to-mel filter bank approximation
    def hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700.0)
    
    def mel_to_hz(mel):
        return 700 * (10**(mel / 2595.0) - 1)
        
    mel_min = hz_to_mel(100)
    mel_max = hz_to_mel(sr / 2)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    fbank = np.zeros((n_mels, int(n_fft // 2 + 1)))
    
    for m in range(1, n_mels + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - bin_points[m - 1]) / (bin_points[m] - bin_points[m - 1] + 1e-6)
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (bin_points[m + 1] - k) / (bin_points[m + 1] - bin_points[m] + 1e-6)
            
    # Matrix multiplication
    mel_spec = np.dot(fbank, power_spec)
    log_mel_spec = np.log(mel_spec + 1e-6)
    return log_mel_spec

if __name__ == "__main__":
    dataset = KeystrokeAudioDataset()
    print(f"Loaded {len(dataset)} keystrokes.")
    sample_audio, meta = dataset[0]
    print(f"Sample 0: {meta['key_id']}, shape={sample_audio.shape}, peak_amp={meta['peak_amplitude']}")
    mel = extract_melspectrogram_numpy(sample_audio)
    print(f"Mel-spectrogram shape for ML input: {mel.shape} (Channels x Time frames)")
