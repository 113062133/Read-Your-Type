"""Train a presence-only model, keeping the seven follow-up trials out of fitting."""
import numpy as np

from audit_checks import TRIALS, load_trial
from train_activity import DATA, build, save_forest, split
from typing_activity import ActivityModel, FIELD_MODEL, SENSITIVE_CUTOFF

PILOTS = ("quiet-1797446280843965000", "noisy-1797446578514135000", "noisy-1797446695972183000")


def pilot_data():
    held_out = {name for names in TRIALS.values() for name in names}
    if held_out.intersection(PILOTS):
        raise ValueError("Pilot and follow-up trials overlap")
    trials = np.stack([load_trial(DATA / "activity-checks" / f"{name}.npz") for name in PILOTS])
    # The first two seconds are transition time in the training prompts only.
    features = trials[:, :, 2:].reshape(-1, 120)
    active = np.tile(np.repeat([False, True, True], 18), len(PILOTS))
    return features, active


def main():
    from sklearn.ensemble import ExtraTreesClassifier

    train, validation = split()
    features, counts = build(train)
    pilot, prompted = pilot_data()
    forest = ExtraTreesClassifier(n_estimators=160, max_depth=16, min_samples_leaf=2,
                                  max_features=0.40, random_state=42, n_jobs=2)
    forest.fit(np.vstack((features, pilot)), np.r_[counts > 0, prompted],
               sample_weight=np.r_[np.ones(len(counts)), np.full(len(prompted), 5)])
    check, truth = build(validation)
    save_forest(forest, SENSITIVE_CUTOFF, FIELD_MODEL, binary=True)
    field = ActivityModel(FIELD_MODEL)
    prob = field.scores(check)[:, 0]
    np.testing.assert_allclose(prob, forest.predict_proba(check)[:, 1])
    pred = prob >= field.cutoff
    print(f"Validation recall {pred[truth > 0].mean():.1%}, "
          f"false positive rate {pred[truth == 0].mean():.1%}")
    print(FIELD_MODEL)


if __name__ == "__main__":
    main()
