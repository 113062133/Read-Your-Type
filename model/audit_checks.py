"""Reproduce the seven follow-up activity trials, excluding the three pilot trials."""
import json

import numpy as np

from typing_activity import ActivityModel, ROOT, SENSITIVE_CUTOFF


# Both volume settings were saved as noisy. The participant confirmed the order.
TRIALS = {
    "quiet": ("quiet-1797447356419034000", "quiet-1797447446642339000"),
    "medium": ("noisy-1797447622335842000", "noisy-1797447711995575000"),
    "loud": ("noisy-1797447802850595000", "noisy-1797447884533007000",
             "noisy-1797447985243238000"),
}


def load_trial(path):
    with np.load(path, allow_pickle=False) as trial:
        if trial["conditions"].tolist() != ["background", "normal", "light"]:
            raise ValueError(f"Unexpected prompt order in {path}")
        features = trial["features"]
    if features.shape != (3, 20, 120) or not np.isfinite(features).all():
        raise ValueError(f"Incomplete or invalid trial: {path}")
    return features


def summarize(active):
    """Count seconds, never treating the estimated press count as ground truth."""
    trials, _, duration = active.shape
    background, normal, light = active.sum(axis=(0, 2)).tolist()
    return dict(seconds_per_condition=trials * duration, background=background,
                normal=normal, light=light, coverage=float(active[:, 1:].mean()),
                coverage_after_two_seconds=float(active[:, 1:, 2:].mean()))


def main():
    model = ActivityModel()
    groups = {name: np.stack([load_trial(ROOT / "activity-checks" / f"{trial}.npz")
                              for trial in trials]) for name, trials in TRIALS.items()}
    all_trials = np.concatenate(list(groups.values()))
    if len(np.unique(all_trials.reshape(len(all_trials), -1), axis=0)) != len(all_trials):
        raise ValueError("Duplicate trial data")
    results = {}
    for cutoff in (model.cutoff, 0.70, SENSITIVE_CUTOFF, 0.60):
        detections = {}
        for name, features in groups.items():
            counts = model.estimate(features.reshape(-1, 120), cutoff=cutoff)
            detections[name] = counts.reshape(features.shape[:-1]) > 0
        detections["overall"] = np.concatenate(list(detections.values()))
        results[f"{cutoff:.2f}"] = {k: summarize(v) for k, v in detections.items()}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
