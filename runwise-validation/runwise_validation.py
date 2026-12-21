"""Reference implementation for Runwise Validation; does not modify the original repository.

Run: python runwise_validation.py --data-dir path/to/eegmmidb --out-dir results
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
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline


RUNS = (4, 8, 12)
SUBJECTS = range(1, 21)
SEEDS = range(10)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_subject(data_dir, subject):
    """Filter and epoch each recording independently; retain its run ID."""
    data, labels, groups, manifest = [], [], [], []
    for run in RUNS:
        path = data_dir / f"S{subject:03d}R{run:02d}.edf"
        raw = mne.io.read_raw_edf(path, preload=True)
        mne.datasets.eegbci.standardize(raw)
        assert len(raw.ch_names) == 64 and raw.info["sfreq"] == 160
        raw.filter(7, 30)
        events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2})
        epochs = mne.Epochs(raw, events, event_id={"left": 1, "right": 2},
                            tmin=0.5, tmax=2.5, baseline=None, preload=True)
        x, y = epochs.get_data(), epochs.events[:, 2]
        assert x.shape == (15, 64, 321) and np.isfinite(x).all()
        assert set(y) == {1, 2}
        data.append(x)
        labels.append(y)
        groups.append(np.full(len(y), run))
        manifest.append({
            "subject": subject, "run": run, "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "channels": len(raw.ch_names), "sampling_hz": raw.info["sfreq"],
            "imagery_events": len(events), "retained_epochs": len(y),
            "left_trials": int((y == 1).sum()), "right_trials": int((y == 2).sum()),
            "samples_per_epoch": x.shape[-1],
        })
    return np.concatenate(data), np.concatenate(labels), np.concatenate(groups), manifest


def decoder():
    """CSP and LDA are refitted using only training epochs in each fold."""
    return Pipeline([("csp", CSP(n_components=4)), ("lda", LinearDiscriminantAnalysis())])


def evaluate(subject, x, y, groups):
    row = {"subject": subject}
    fold_rows = []
    for k in (5, 3):
        method = f"random_{k}fold"
        seed_means = []
        for seed in SEEDS:
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            splits = list(cv.split(x, y))
            scores = cross_val_score(decoder(), x, y, cv=splits, error_score="raise")
            seed_means.append(scores.mean())
            for fold, ((train, test), score) in enumerate(zip(splits, scores), 1):
                fold_rows.append({"subject": subject, "method": method, "seed": seed,
                                  "fold": fold, "test_run": "", "n_train": len(train),
                                  "n_test": len(test), "accuracy": float(score)})
        row[method] = float(np.mean(seed_means))
        row[f"{method}_seed_sd"] = float(np.std(seed_means))
    splits = list(LeaveOneGroupOut().split(x, y, groups))
    scores = cross_val_score(decoder(), x, y, cv=splits, error_score="raise")
    for fold, ((train, test), score) in enumerate(zip(splits, scores), 1):
        assert len(train) == 30 and len(test) == 15
        assert not set(groups[train]) & set(groups[test])
        run = int(groups[test][0])
        row[f"holdout_r{run:02d}"] = float(score)
        fold_rows.append({"subject": subject, "method": "leave_one_run_out", "seed": "",
                          "fold": fold, "test_run": run, "n_train": len(train),
                          "n_test": len(test), "accuracy": float(score)})
    row["leave_one_run_out"] = float(np.mean(scores))
    row["loro_minus_random_5fold"] = row["leave_one_run_out"] - row["random_5fold"]
    row["loro_minus_random_3fold"] = row["leave_one_run_out"] - row["random_3fold"]
    return row, fold_rows


def paired_summary(rows, comparator):
    x = np.array([r["leave_one_run_out"] for r in rows])
    y = np.array([r[comparator] for r in rows])
    d = x - y
    test = stats.ttest_rel(x, y)
    low, high = stats.t.interval(.95, len(d)-1, loc=d.mean(), scale=stats.sem(d))
    tol = 1e-10
    return {"n_subjects": len(rows), "loro_mean": float(x.mean()),
            "comparator_mean": float(y.mean()), "mean_difference": float(d.mean()),
            "sd_difference": float(d.std(ddof=1)), "ci95": [float(low), float(high)],
            "t": float(test.statistic), "df": len(d)-1, "p_two_sided": float(test.pvalue),
            "loro_lower": int((d < -tol).sum()), "loro_higher": int((d > tol).sum()),
            "ties": int((np.abs(d) <= tol).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")
    versions = {"python": platform.python_version(), "mne": mne.__version__,
                "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    print("Versions:", versions, flush=True)
    rows, folds, manifest = [], [], []
    for subject in SUBJECTS:
        x, y, groups, records = load_subject(args.data_dir, subject)
        row, fold_rows = evaluate(subject, x, y, groups)
        rows.append(row)
        folds.extend(fold_rows)
        manifest.extend(records)
        print(f"S{subject:03d}: random 5-fold {row['random_5fold']:.3f}; "
              f"random 3-fold {row['random_3fold']:.3f}; "
              f"leave-one-run-out {row['leave_one_run_out']:.3f}", flush=True)
    write_csv(args.out_dir / "subject_results.csv", rows)
    write_csv(args.out_dir / "fold_results.csv", folds)
    write_csv(args.out_dir / "recording_manifest.csv", manifest)
    summaries = {"versions": versions, "total_epochs": sum(r["retained_epochs"] for r in manifest),
                 "primary_matched_size": paired_summary(rows, "random_3fold"),
                 "secondary_original_benchmark": paired_summary(rows, "random_5fold"),
                 "sensitivity_excluding_pilot": paired_summary(rows[2:], "random_3fold")}
    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
