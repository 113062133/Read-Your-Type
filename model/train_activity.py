"""Train a one-second activity model on disjoint recordings and validate it."""
import csv
import json

import numpy as np
import soundfile as sf

from audit_demo import DATA, GROUPS, RUN, with_white_noise
from typing_activity import MODEL, SR, ActivityModel, summary

# Reuse the experiment's recording-level split. Ignore older test sets.
NEGATIVE = "session-20261207-232213-09a0b03e05"
LABELS = set("abcdefghijklmnopqrstuvwxyz0123456789") | {"enter", "space", "backspace"}
ACTIVITY_WEIGHT = 2.0  # Make the binary output comparable to counts in the regression loss.


def read_session(name, negative):
    root = DATA / "non_key_data" if negative else DATA
    path, = (root / "recordings").glob(f"*/{name}")
    audio, sr = sf.read(path / "audio.wav", dtype="float32")
    if sr != SR or audio.ndim != 1 or json.loads((path / "meta.json").read_text())["input_overflow"]:
        raise ValueError(f"Invalid recording {name}")
    counts = np.zeros(len(audio) // SR, dtype=int)
    with (path / "events.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            second = int(row["sample"]) // SR
            if not 0 <= second < len(counts):
                continue
            if negative:
                # A "touch" session can still contain physical key events.
                counts[second] = -1
            elif row["key"] in LABELS:
                counts[second] += 1
    return audio, counts


def windows(audio):
    n = len(audio) // SR
    return np.stack([summary(x) for x in audio[:n * SR].reshape(n, SR)])


def split():
    audit = json.loads((RUN / "training-audit-20261210.json").read_text())
    seen = {name for group in GROUPS.values() for name in group} | {NEGATIVE}
    train, validation = [], []
    for row in audit["replayed_validation"]["detector_and_audio_split"]:
        name, role = row["id"], row["role"]
        if role not in ("train", "noise_train", "light_validation", "noise_validation"):
            continue
        if name in seen:
            raise ValueError(f"Recording split overlap: {name}")
        seen.add(name)
        # One early recording has 82 unknown key labels. Avoid treating them as silence.
        if name == "session-20261207-222025-3722a3c2d3":
            continue
        group = train if role.endswith("train") else validation
        group.append((name, role.startswith("noise")))
    return train, validation


def build(sessions):
    X, y = [], []
    for name, negative in sessions:
        audio, counts = read_session(name, negative)
        for samples in (audio, with_white_noise(audio, name)):
            X.append(windows(samples)[counts >= 0])
            y.append(counts[counts >= 0])
    return np.vstack(X), np.concatenate(y)


def select_cutoff(prob, counts):
    # Balanced accuracy gives inactive seconds equal weight to typing seconds.
    active = counts > 0
    def balanced(t):
        return ((prob[active] >= t).mean() + (prob[~active] < t).mean()) / 2
    return max(np.arange(0.1, 0.91, 0.01), key=lambda t: (balanced(t), t))


def save_forest(forest, cutoff, path, *, binary=False):
    trees = [m.tree_ for m in forest.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])
    children = [np.column_stack((t.children_left, t.children_right)) + offset
                for t, offset in zip(trees, roots)]
    if binary:
        # sklearn versions store either counts or proportions in classifier leaves.
        values = np.vstack([t.value[:, 0, :] for t in trees])
        outputs = values[:, 1:] / values.sum(axis=1, keepdims=True)
    else:
        outputs = np.vstack([t.value[:, :, 0] for t in trees])
        outputs[:, 0] /= ACTIVITY_WEIGHT
    np.savez_compressed(path, roots=roots, children=np.vstack(children).astype(np.int32),
                        feature=np.concatenate([t.feature for t in trees]).astype(np.int16),
                        threshold=np.concatenate([t.threshold for t in trees]),
                        outputs=outputs, cutoff=cutoff)


def main():
    from sklearn.ensemble import ExtraTreesRegressor
    train, validation = split()
    print(f"Training {len(train)} sessions, validating {len(validation)}", flush=True)
    X, y = build(train)
    V, truth = build(validation)
    forest = ExtraTreesRegressor(n_estimators=128, max_depth=16, min_samples_leaf=2,
                                 max_features=0.55, random_state=42, n_jobs=2)
    forest.fit(X, np.column_stack(((y > 0) * ACTIVITY_WEIGHT, y)))
    prob, counts = forest.predict(V).T
    prob /= ACTIVITY_WEIGHT
    cutoff = select_cutoff(prob, truth)
    save_forest(forest, cutoff, MODEL)
    pred = ActivityModel().estimate(V)
    np.testing.assert_array_equal(pred, np.where(prob >= cutoff, np.maximum(1, np.rint(counts)), 0))
    print(f"Validation cutoff {cutoff:.2f}, active recall {(pred[truth>0]>0).mean():.1%}, "
          f"inactive false positive rate {(pred[truth==0]>0).mean():.1%}, "
          f"count MAE {np.abs(pred-truth).mean():.3f}")
    print(MODEL)


if __name__ == "__main__":
    main()
