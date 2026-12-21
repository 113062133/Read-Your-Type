"""Compare all web demo settings using the same prompt summaries and original audio."""
import json

import numpy as np

from audit_checks import TRIALS, load_trial, summarize
from train_activity import DATA, GROUPS, NEGATIVE, read_session, windows
from typing_activity import ActivityModel, FIELD_MODEL, compare_activity


def main():
    base, field = ActivityModel(), ActivityModel(FIELD_MODEL)
    results = {}
    groups = {group: np.stack([load_trial(DATA / "activity-checks" / f"{name}.npz") for name in names])
              for group, names in TRIALS.items()}
    groups["overall"] = np.concatenate(list(groups.values()))
    for group, features in groups.items():
        decisions = compare_activity(base, field, features.reshape(-1, 120))
        results[group] = {name: summarize(flags.reshape(features.shape[:-1])) for name, flags in decisions.items()}

    for group, names in {**GROUPS, "touch": [NEGATIVE]}.items():
        sessions = [read_session(name, name == NEGATIVE) for name in names]
        truth = np.concatenate([counts for _, counts in sessions])
        features = np.vstack([windows(samples) for samples, _ in sessions])
        decisions = compare_activity(base, field, features)
        results["recording_" + group] = {
            name: dict(detected=int(flags[truth > 0].sum()), active=int((truth > 0).sum()),
                       false_positive=int(flags[truth == 0].sum()), inactive=int((truth == 0).sum()))
            for name, flags in decisions.items()}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
