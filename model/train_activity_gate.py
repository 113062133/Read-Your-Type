"""Independent, whole-second activity gate. Only returns a presence decision."""
import json

import numpy as np
from scipy.signal import lfilter

from audit_checks import TRIALS, load_trial
from speech_activity import load_audio, speech_examples
from train_activity import DATA, GROUPS, NEGATIVE, build, read_session, save_forest, split, windows
from train_field_activity import PILOTS, pilot_data
from typing_activity import ActivityModel, FIELD_MODEL, SPEECH_MODEL, SR, GATE_MODEL, SENSITIVE_CUTOFF

LIBRARY = "noisy-1797486104613629000"


def room_noise(length, voices, rng):
    """Generate three levels of synthetic room noise with two overlapping voices."""
    for db in (-51, -43, -36):
        room = lfilter([1], [1, -rng.uniform(.8, .99)], rng.normal(size=length))
        room /= room.std()
        for voice in rng.choice(len(voices), size=2):
            x = voices[voice]
            room += np.resize(np.roll(x, rng.integers(len(x))), length) / x.std()
        yield room * (10 ** (db / 20) / room.std())


def noisy_examples(sessions, voices, seed, *, background=False):
    """Include matched background-only controls for training, even during pauses."""
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for name, negative in sessions:
        audio, counts = read_session(name, negative)
        keep = counts >= 0
        for noise in room_noise(len(audio), voices, rng):
            features.append(windows(audio + noise)[keep])
            labels.append(counts[keep] > 0)
            if background:
                features.append(windows(noise))
                labels.append(np.zeros(len(features[-1]), bool))
    return np.vstack(features), np.concatenate(labels)


def fit():
    from sklearn.ensemble import ExtraTreesClassifier

    sessions, validation = split()
    voices = [load_audio(DATA / 'activity-voices' / f'train_{suffix}.aiff') for suffix in 'abc']
    test = load_audio(DATA / 'activity-voices/test.aiff')
    if any(np.array_equal(test, voice) for voice in voices):
        raise ValueError('Duplicate speech reference')
    original, counts = build(sessions)
    mixed, labels = speech_examples(sessions, voices, [-52, -43, -36], 73)
    noisy, presence = noisy_examples(sessions, voices, 183, background=True)
    pure = np.vstack([windows(x) for x in voices])
    pilot, prompted = pilot_data()
    x = np.vstack((original, mixed, noisy, pure, pilot))
    y = np.concatenate((counts > 0, labels, presence, np.zeros(len(pure), bool), prompted))
    weights = np.where(y, 1., 3.)
    start = len(original) + len(mixed)
    weights[start:start + len(presence)] = np.where(presence, 1., 1.5)
    weights[-len(prompted):] = 8
    forest = ExtraTreesClassifier(n_estimators=192, max_depth=18, max_features=.35,
                                  min_samples_leaf=2, random_state=183, n_jobs=2)
    forest.fit(x, y, sample_weight=weights)
    # Match the existing speech and field demo cutoff. No cutoff search on follow-ups.
    cutoff = SENSITIVE_CUTOFF
    clean, truth = build(validation)
    conditions = [(clean, truth > 0), speech_examples(validation, voices, [-43, -36], 92),
                  noisy_examples(validation, voices, 184, background=True)]
    validation_results = {}
    for key, (features, active) in zip(('original_white', 'speech', 'room'), conditions):
        flags = forest.predict_proba(features)[:, 1] >= cutoff
        validation_results[key] = metrics(flags, active)
    save_forest(forest, cutoff, GATE_MODEL, binary=True)
    np.testing.assert_allclose(ActivityModel(GATE_MODEL).scores(clean)[:, 0],
                               forest.predict_proba(clean)[:, 1])
    return dict(sessions=len(sessions), pilots=len(PILOTS), validation=len(validation),
                rows=len(y), positive=int(y.sum()), cutoff=cutoff, validation_results=validation_results)


def metrics(flags, active):
    return dict(hit=int(flags[active].sum()), active=int(active.sum()),
                false=int(flags[~active].sum()), inactive=int((~active).sum()))


def audit():
    models = {name: ActivityModel(path) for name, path in
              [('field', FIELD_MODEL), ('speech', SPEECH_MODEL), ('gate', GATE_MODEL)]}
    results = {}

    def compare(name, features, truth):
        results[name] = {k: metrics(m.scores(features)[:, 0] >= m.cutoff, truth)
                         for k, m in models.items()}

    test = load_audio(DATA / 'activity-voices/test.aiff')
    pure = windows(test)
    compare('voice_only', pure, np.zeros(len(pure), bool))
    # Noise-only controls use the same held-out voice and room generator.
    for group, names in {**GROUPS, 'touch': [NEGATIVE]}.items():
        sessions = [(name, name == NEGATIVE) for name in names]
        data = [read_session(*s) for s in sessions]
        counts = np.concatenate([c for _, c in data])
        compare(group, np.vstack([windows(x) for x, _ in data])[counts >= 0], counts[counts >= 0] > 0)
        for db in (-43, -36):
            compare(f'{group}_voice_{db}', *speech_examples(sessions, [test], [db], 88))
        compare(group + '_room', *noisy_examples(sessions, [test], 185))
    length = len(read_session(NEGATIVE, True)[0])
    room = np.vstack([windows(x) for x in room_noise(length, [test], np.random.default_rng(185))])
    compare('room_only', room, np.zeros(len(room), bool))
    for group, trials in {**TRIALS, 'library': [LIBRARY]}.items():
        if set(trials).intersection(PILOTS):
            raise ValueError('Training and follow-up prompts overlap')
        x = np.stack([load_trial(DATA / 'activity-checks' / f'{t}.npz') for t in trials])
        for i, kind in enumerate(['background', 'normal', 'light']):
            compare(group + '_' + kind, x[:, i].reshape(-1, 120), np.full(20 * len(x), i > 0))
    return results


if __name__ == '__main__':
    report = dict(training=fit(), comparisons=audit())
    print(json.dumps(report, indent=2))
    (DATA / 'activity-gate-report.json').write_text(json.dumps(report, indent=2) + '\n')
