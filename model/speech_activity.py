"""Train and evaluate only the one-second typing presence flag with speech."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from audit_checks import TRIALS, load_trial
from train_activity import DATA, GROUPS, NEGATIVE, build, read_session, save_forest, split, windows
from train_field_activity import pilot_data
from typing_activity import ActivityModel, FIELD_MODEL, SPEECH_MODEL, SR, SENSITIVE_CUTOFF


def load_audio(path):
    x, rate = sf.read(path, always_2d=True, dtype="float32")
    x = x.mean(axis=1)
    if len(x) < rate or not np.isfinite(x).all() or x.std() < 1e-8:
        raise ValueError(f"Invalid or silent reference: {path}")
    return resample_poly(x, SR, rate) if rate != SR else x


def speech_examples(sessions, voices, levels, seed):
    """Return only pooled features and binary labels. Mix levels are absolute dBFS."""
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for name, negative in sessions:
        audio, counts = read_session(name, negative)
        for db in levels:
            voice = voices[rng.integers(len(voices))]
            offset = rng.integers(len(voice))
            background = np.resize(np.roll(voice, offset), len(audio)) * (10 ** (db / 20) / voice.std())
            features.append(windows(audio + background)[counts >= 0])
            labels.append(counts[counts >= 0] > 0)
    return np.vstack(features), np.concatenate(labels)


def train(voices, path):
    from sklearn.ensemble import ExtraTreesClassifier

    sessions, _ = split()
    original, counts = build(sessions)
    pilot, prompted = pilot_data()
    mixed, labels = speech_examples(sessions, voices, [-52, -43, -36], 73)
    voice_only = np.vstack([windows(voice) for voice in voices])
    X = np.vstack((original, mixed, voice_only, pilot))
    y = np.concatenate((counts > 0, labels, np.zeros(len(voice_only), bool), prompted))
    # Counterbalance false alarms on non-typing windows, including desk and touch.
    weights = np.where(y, 1., 3.)
    weights[-len(pilot):] = 5
    forest = ExtraTreesClassifier(n_estimators=160, max_depth=16, min_samples_leaf=2,
                                  max_features=.40, random_state=42, n_jobs=2)
    forest.fit(X, y, sample_weight=weights)
    save_forest(forest, SENSITIVE_CUTOFF, path, binary=True)
    np.testing.assert_allclose(ActivityModel(path).scores(X)[:, 0], forest.predict_proba(X)[:, 1])


def evaluate(path, test_voice, recording):
    models = [ActivityModel(FIELD_MODEL), ActivityModel(path)]

    def report(name, X, active=None):
        output = []
        for model in models:
            flags = model.scores(X)[:, 0] >= model.cutoff
            if active is None:
                output.append(f"triggered {flags.sum()}/{len(flags)}")
            else:
                output.append(f"hit {flags[active].sum()}/{active.sum()}, "
                              f"false {flags[~active].sum()}/{(~active).sum()}")
        print(name, " | ".join(output))

    for group, names in GROUPS.items():
        sessions = [(name, False) for name in names]
        for db in (-43, -36):
            report(f"{group} speech {db}", *speech_examples(sessions, [test_voice], [db], 88))
        data = [read_session(name, False) for name in names]
        report(group, np.vstack([windows(x) for x, _ in data]), np.concatenate([y > 0 for _, y in data]))
    pure = windows(test_voice)
    report("speech only", pure, np.zeros(len(pure), dtype=bool))
    audio, counts = read_session(NEGATIVE, True)
    report("touch", windows(audio)[counts >= 0], counts[counts >= 0] > 0)
    for name, trials in TRIALS.items():
        X = np.stack([load_trial(DATA / "activity-checks" / f"{t}.npz") for t in trials])
        report(name, X.reshape(-1, 120), np.tile(np.repeat([False, True, True], 20), len(trials)))
    if recording:
        report("unlabelled recording", windows(load_audio(recording)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voices", type=Path, help="Directory with train_*.aiff and a separate test.aiff")
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model", type=Path, default=SPEECH_MODEL)
    args = parser.parse_args()
    test = load_audio(args.voices / "test.aiff")
    if args.train:
        voices = [load_audio(name) for name in sorted(args.voices.glob("train_*.aiff"))]
        if not voices or any(np.array_equal(test, voice) for voice in voices):
            parser.error("Training and evaluation require separate speech references.")
        train(voices, args.model)
    evaluate(args.model, test, args.recording)


if __name__ == "__main__":
    main()
