"""Offline listening-quality checks. Never runs a recognizer or writes any audio."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from scripts.speech_source_separation import remove_speech
from scripts.audiosep_separation import extract_target_audio
from speech_activity import load_audio
from train_activity import DATA, GROUPS, SR, read_session


def relative_db(x, reference):
    return float(10 * np.log10(max(np.mean(x.astype(float)**2), 1e-20) /
                               max(np.mean(reference.astype(float)**2), 1e-20)))


def si_sdr(x, reference):
    """Measure reference fidelity independently of output volume."""
    x = x.astype(float) - x.mean(dtype=float)
    y = reference.astype(float) - reference.mean(dtype=float)
    if not np.any(y):
        raise ValueError('Missing reference signal')
    aligned = y * (x @ y / (y @ y))
    if not np.any(aligned):
        return -200.
    return relative_db(aligned, x - aligned)


def audit():
    voice = load_audio(DATA / 'activity-voices/test.aiff')
    voice_only = voice[:6 * SR]
    residual, info = extract_target_audio(voice_only, SR)
    print('Voice only:', relative_db(residual, voice_only), info, flush=True)
    rows = []
    rng = np.random.default_rng(44)
    for i, name in enumerate(n for group in GROUPS.values() for n in group):
        recording, _ = read_session(name, False)
        mid = len(recording) // 2
        target = recording[mid - 2 * SR:mid + 2 * SR]
        ref = np.pad(target, (2 * SR, 0))
        speech = voice[i * 6 * SR:(i + 1) * 6 * SR]
        for kind, noise in [('speech', speech), ('hiss', rng.normal(size=len(ref)))]:
            for snr in (0, -10):
                mix = (ref + noise * (target.std() / noise[2 * SR:].std()) * 10**(-snr / 20)).astype('f')
                separated, _ = extract_target_audio(mix, SR)
                speech_removed = np.clip(remove_speech(mix, SR)[0], -1, 1).astype('f')
                combined, _ = extract_target_audio(speech_removed, SR)
                row = {'source': i, 'noise': kind, 'snr': snr}
                for label, audio in [('mix', mix), ('audiosep', separated), ('clearvoice', speech_removed),
                                     ('combined', combined)]:
                    row[label] = dict(fidelity=si_sdr(audio[2 * SR:], target),
                                      background_db=relative_db(audio[:2 * SR], mix[:2 * SR]))
                rows.append(row)
                print(i, kind, snr, [round(row[k]['fidelity'], 2) for k in ('mix','audiosep','clearvoice','combined')], flush=True)
    result = dict(voice_only_db=relative_db(residual, voice_only), voice_only_info=info, mixes=rows)
    (DATA / 'audio-preview-audit.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    import os
    import torch
    os.chdir(DATA)
    torch.set_num_threads(4)
    audit()
