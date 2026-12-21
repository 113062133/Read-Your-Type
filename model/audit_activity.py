"""Compare one-second activity and count estimates on the same held-out audio."""
import json

import numpy as np

from audit_demo import GROUPS, RUN, stream_counts, with_white_noise
from train_activity import NEGATIVE, read_session, windows
from typing_activity import ActivityModel, SR


def metrics(truth, pred):
    active = truth > 0
    detected = pred > 0
    correct = int(np.sum(active & detected))
    false = int(np.sum(~active & detected))
    missed = int(np.sum(active & ~detected))
    return dict(active=correct + missed, inactive=int((~active).sum()), detected=correct,
                missed=missed, false_positive=false,
                recall=correct / (correct + missed) if active.any() else None,
                precision=correct / (correct + false) if detected.any() else None,
                true_count=int(truth.sum()), estimated_count=int(pred.sum()),
                count_mae=float(np.mean(np.abs(truth - pred))))


def evaluate(client, model, sessions, negative=False):
    clean, noisy = [], []
    for name, expected in sessions.items():
        audio, truth = read_session(name, negative)
        valid = truth >= 0
        if truth[valid].sum() != expected:
            raise ValueError(f"Unexpected reference count for {name}")
        for table, samples in ((clean, audio), (noisy, with_white_noise(audio, name))):
            old = np.zeros((len(truth), 2), dtype=int)
            stream_counts(client, samples, SR, [], seconds=old)
            estimate = model.estimate(windows(samples))
            table.append(np.column_stack((truth, old, estimate))[valid])
    result = {}
    for condition, table in (("original", clean), ("white_noise", noisy)):
        truth, raw, accepted, estimate = np.vstack(table).T
        result[condition] = {label: metrics(truth, values) for label, values in
                             (("old_candidates", raw), ("old_output", accepted), ("activity", estimate))}
    return result


def main():
    import api_server
    from fastapi.testclient import TestClient

    api_server.CLF = api_server.KeyClassifier(RUN / "best.pt", device="cpu")
    model = ActivityModel()
    with TestClient(api_server.app) as client:
        result = {group: evaluate(client, model, sessions) for group, sessions in GROUPS.items()}
        result["touch_control"] = evaluate(client, model, {NEGATIVE: 0}, negative=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
