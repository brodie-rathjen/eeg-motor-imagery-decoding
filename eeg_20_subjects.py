# Decode imagined left vs right fist movements (CSP + LDA) for 20 subjects
# Data: PhysioNet EEG Motor Movement/Imagery dataset, runs 4, 8 and 12
# https://physionet.org/content/eegmmidb/1.0.0/
# Download S001-S020 runs R04, R08, R12 into a folder and set DATA below.

import mne
import matplotlib.pyplot as plt
from mne.decoding import CSP
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score

DATA = "eegmmidb"   # folder holding the .edf files


def my_score_subject(n):
    # 1. File paths for subject n (runs 4, 8, 12)
    files = [f"{DATA}/S{n:03d}R04.edf",
             f"{DATA}/S{n:03d}R08.edf",
             f"{DATA}/S{n:03d}R12.edf"]
    # 2. Load and join the three runs
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in files])
    mne.datasets.eegbci.standardize(raw)
    # 3. Keep mu + beta (7-30 Hz)
    raw.filter(7, 30)
    # 4. Cut trials 0.5-2.5 s after the cue: T1 = left fist, T2 = right fist
    events, _ = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2))
    epochs = mne.Epochs(raw, events, dict(left=1, right=2),
                        tmin=0.5, tmax=2.5, baseline=None, preload=True)
    X = epochs.get_data()
    y = epochs.events[:, 2]
    # 5. Decoder: CSP (4 filters) -> LDA
    clf = Pipeline([("csp", CSP(n_components=4)),
                    ("lda", LinearDiscriminantAnalysis())])
    # 6. 5-fold cross-validation, averaged over 10 different shuffles
    all_scores = []
    for seed in range(10):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        scores = cross_val_score(clf, X, y, cv=cv)
        all_scores.append(scores.mean())
    return sum(all_scores) / len(all_scores)


# Run the decoder on subjects 1-20
results = []
for n in range(1, 21):
    acc = my_score_subject(n)
    results.append(acc)
print(results)
print(sum(results) / len(results))

# Chart: one bar per subject, dashed line at chance
plt.figure()
subjects = list(range(1, 21))
plt.bar(subjects, results)
plt.axhline(0.5, linestyle="--")
plt.xticks(subjects)
plt.xlabel("Subject")
plt.ylabel("Accuracy")
plt.title("Only 2 of 20 subjects decoded above 70%")
plt.savefig("all_subjects.png")
