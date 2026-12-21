"""Compare prespecified EEG electrode groups with leave-one-run-out validation.

Run: python visual_confounds.py --data-dir path/to/eegmmidb --out-dir results
The input recordings and original research repository are not modified.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import mne
import numpy as np
import scipy
import sklearn
from mne.decoding import CSP
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline

RUNS = (4, 8, 12)
SUBJECTS = range(1, 21)
# Equal-sized, bilaterally symmetric subsets, specified before classification.
CHANNEL_GROUPS = {
    "all_channels": None,
    "sensorimotor": ["FC3", "FC4", "C3", "C4", "CP3", "CP4"],
    "posterior": ["O1", "O2", "PO3", "PO4", "PO7", "PO8"],
    "frontal": ["Fp1", "Fp2", "AF3", "AF4", "F3", "F4"],
}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_subject(data_dir, subject):
    data, labels, groups, manifest = [], [], [], []
    channels = None
    for run in RUNS:
        path = data_dir / f"S{subject:03d}R{run:02d}.edf"
        raw = mne.io.read_raw_edf(path, preload=True)
        mne.datasets.eegbci.standardize(raw)
        assert len(raw.ch_names) == 64 and raw.info["sfreq"] == 160
        if channels is None:
            channels = raw.ch_names.copy()
        assert raw.ch_names == channels
        raw.filter(7, 30)
        events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2})
        ep = mne.Epochs(raw, events, event_id={"left": 1, "right": 2},
                        tmin=0.5, tmax=2.5, baseline=None, preload=True)
        x, y = ep.get_data(), ep.events[:, 2]
        assert x.shape == (15, 64, 321) and np.isfinite(x).all()
        data.append(x)
        labels.append(y)
        groups.append(np.full(len(y), run))
        manifest.append({"subject": subject, "run": run, "file": path.name,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "channels": len(raw.ch_names), "sampling_hz": raw.info["sfreq"],
                         "retained_epochs": len(y)})
    return np.concatenate(data), np.concatenate(labels), np.concatenate(groups), channels, manifest


def decoder():
    return Pipeline([("csp", CSP(n_components=4)),
                     ("lda", LinearDiscriminantAnalysis())])


def evaluate(subject, x, y, groups, channels):
    row = {"subject": subject}
    results = []
    splits = list(LeaveOneGroupOut().split(x, y, groups))
    for method, names in CHANNEL_GROUPS.items():
        picks = list(range(len(channels))) if names is None else [channels.index(n) for n in names]
        data = x[:, picks, :]
        accuracy, balanced, correct = [], [], []
        for train, test in splits:
            assert len(train) == 30 and len(test) == 15
            assert not set(groups[train]) & set(groups[test])
            clf = decoder()
            clf.fit(data[train], y[train])
            pred = clf.predict(data[test])
            a = float(accuracy_score(y[test], pred))
            b = float(balanced_accuracy_score(y[test], pred))
            c = int((pred == y[test]).sum())
            accuracy.append(a)
            balanced.append(b)
            correct.append(c)
            results.append({"subject": subject, "channel_group": method,
                            "channel_count": len(picks), "test_run": int(groups[test][0]),
                            "n_train": len(train), "n_test": len(test),
                            "accuracy": a, "balanced_accuracy": b,
                            "correct": c, "confusion": json.dumps(
                                confusion_matrix(y[test], pred, labels=[1, 2]).tolist())})
        row[f"{method}_accuracy"] = float(np.mean(accuracy))
        row[f"{method}_balanced_accuracy"] = float(np.mean(balanced))
        row[f"{method}_correct"] = sum(correct)
    row["sensorimotor_minus_frontal"] = row["sensorimotor_accuracy"] - row["frontal_accuracy"]
    row["sensorimotor_minus_all"] = row["sensorimotor_accuracy"] - row["all_channels_accuracy"]
    return row, results


def paired_summary(rows, first, second):
    a = np.array([r[f"{first}_accuracy"] for r in rows])
    b = np.array([r[f"{second}_accuracy"] for r in rows])
    d = a-b
    t = stats.ttest_rel(a, b)
    ci = stats.t.interval(.95, len(d)-1, loc=d.mean(), scale=stats.sem(d))
    tol = 1e-10
    return {"n_subjects": len(rows), "first": first, "second": second,
            "first_mean": float(a.mean()), "second_mean": float(b.mean()),
            "mean_difference": float(d.mean()), "sd_difference": float(d.std(ddof=1)),
            "ci95": [float(i) for i in ci], "paired_t": float(t.statistic),
            "df": len(d)-1, "p_two_sided": float(t.pvalue),
            "first_higher": int((d>tol).sum()), "first_lower": int((d< -tol).sum()),
            "ties": int((np.abs(d)<=tol).sum())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args=parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")
    versions={"python":platform.python_version(),"mne":mne.__version__,"numpy":np.__version__,
              "scipy":scipy.__version__,"scikit-learn":sklearn.__version__}
    rows,folds,manifest=[],[],[]
    for subject in SUBJECTS:
        x,y,g,channels,records=load_subject(args.data_dir,subject)
        row,fr=evaluate(subject,x,y,g,channels)
        rows.append(row); folds.extend(fr); manifest.extend(records)
        print(f"S{subject:03d}: all {row['all_channels_accuracy']:.3f}; "
              f"sensorimotor {row['sensorimotor_accuracy']:.3f}; frontal {row['frontal_accuracy']:.3f}",flush=True)
    write_csv(args.out_dir/"subject_results.csv",rows)
    write_csv(args.out_dir/"fold_results.csv",folds)
    write_csv(args.out_dir/"recording_manifest.csv",manifest)
    summary={"versions":versions,"channel_groups": CHANNEL_GROUPS,
             "mean_accuracies":{k:float(np.mean([r[f"{k}_accuracy"] for r in rows])) for k in CHANNEL_GROUPS},
             "mean_balanced_accuracies":{k:float(np.mean([r[f"{k}_balanced_accuracy"] for r in rows])) for k in CHANNEL_GROUPS},
             "primary_sensorimotor_vs_frontal":paired_summary(rows,"sensorimotor","frontal"),
             "secondary_sensorimotor_vs_all":paired_summary(rows,"sensorimotor","all_channels")}
    a=np.array([r["posterior_accuracy"] for r in rows])
    t=stats.ttest_1samp(a, .5)
    summary["posterior_vs_chance"]={"t":float(t.statistic),"p_two_sided":float(t.pvalue),"ci95":list(stats.t.interval(.95,len(a)-1,loc=a.mean(),scale=stats.sem(a)))}
    summary["primary_sensorimotor_vs_posterior"]=paired_summary(rows,"sensorimotor","posterior")
    (args.out_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
