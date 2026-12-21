"""Fold-safe ocular-component removal on PhysioNet motor imagery data.

Run: python fold_safe_ica.py --data-dir path/to/eegmmidb --out-dir results
The source recordings and original repository are not modified.
"""
import argparse
import csv
import hashlib
import json
import platform
import warnings
from pathlib import Path

import mne
import numpy as np
import scipy
import sklearn
from mne.decoding import CSP
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline

RUNS = (4, 8, 12)
SUBJECTS = range(1, 21)
METHODS = ("raw", "cleaned", "eye_only")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_subject(data_dir, subject):
    recordings, manifest = {}, []
    for run in RUNS:
        path = data_dir / f"S{subject:03d}R{run:02d}.edf"
        raw = mne.io.read_raw_edf(path, preload=True)
        mne.datasets.eegbci.standardize(raw)
        raw.set_montage("standard_1005")
        assert len(raw.ch_names) == 64 and raw.info["sfreq"] == 160
        recordings[run] = raw
        manifest.append({
            "subject": subject, "run": run, "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "channels": len(raw.ch_names), "sampling_hz": raw.info["sfreq"],
        })
    return recordings, manifest


def epochs(raw, picks=None):
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2})
    ep = mne.Epochs(raw, events, event_id={"left": 1, "right": 2},
                    tmin=0.5, tmax=2.5, baseline=None, preload=True, picks=picks)
    return ep.get_data(), ep.events[:, 2]


def decoder():
    return Pipeline([("csp", CSP(n_components=4)),
                     ("lda", LinearDiscriminantAnalysis())])


def assemble(parts):
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def eye_features(x):
    """Original ocular-associated component control: mean and log variance."""
    x = x[:, 0, :]
    return np.c_[x.mean(1), np.log(x.var(1))]


def evaluate_fold(subject, raws, test_run):
    train_runs = [r for r in RUNS if r != test_run]
    # Fit ICA, and rank ocular associations, strictly on the two training runs.
    train_f = mne.concatenate_raws([raws[r].copy().filter(1, 40) for r in train_runs])
    ica = mne.preprocessing.ICA(n_components=20, method="fastica",
                                random_state=97, max_iter="auto")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        ica.fit(train_f)
        detected, eog_scores = ica.find_bads_eog(
            train_f, ch_name=["Fp1", "Fp2", "Fpz"])
        rmax = np.max(np.abs(np.asarray(eog_scores)), axis=0)
        blink = int(np.argmax(rmax))
    # Same selection as pilot: remove top-ranked frontal component even if
    # the automatic detector does not flag it; record that distinction.
    messages = [str(w.message) for w in captured]
    convergence_warning = any("converg" in msg.lower() for msg in messages)
    converged = not convergence_warning and int(ica.n_iter_) < int(ica.max_iter)
    versions = {}
    for run in RUNS:
        baseline = epochs(raws[run].copy().filter(7, 30))
        cleaned = epochs(ica.apply(raws[run].copy(), exclude=[blink]).filter(7, 30))
        src = ica.get_sources(raws[run].copy().filter(1, 30))
        eye_x, eye_y = epochs(src, picks=[blink])
        eye = (eye_features(eye_x), eye_y)
        assert baseline[0].shape == cleaned[0].shape == (15, 64, 321)
        assert eye[0].shape == (15, 2)
        assert np.array_equal(baseline[1], cleaned[1])
        assert np.array_equal(baseline[1], eye[1])
        assert all(np.isfinite(part[0]).all() for part in (baseline, cleaned, eye))
        versions[run] = {"raw": baseline, "cleaned": cleaned, "eye_only": eye}
    row = {
        "subject": subject, "test_run": test_run,
        "train_runs": " ".join(str(r) for r in train_runs),
        "n_train": 30, "n_test": 15,
        "selected_component": blink, "frontal_abs_correlation": float(rmax[blink]),
        "auto_flagged": bool(blink in detected),
        "flagged_components": " ".join(str(i) for i in detected),
        "ica_iterations": int(ica.n_iter_), "ica_max_iter": int(ica.max_iter),
        "ica_converged": bool(converged), "warnings": " | ".join(messages),
    }
    for method in METHODS:
        x_train, y_train = assemble([versions[r][method] for r in train_runs])
        x_test, y_test = versions[test_run][method]
        clf = LinearDiscriminantAnalysis() if method == "eye_only" else decoder()
        clf.fit(x_train, y_train)
        pred = clf.predict(x_test)
        cm = confusion_matrix(y_test, pred, labels=[1, 2])
        row[f"{method}_accuracy"] = float(accuracy_score(y_test, pred))
        row[f"{method}_balanced_accuracy"] = float(balanced_accuracy_score(y_test, pred))
        row[f"{method}_correct"] = int((pred == y_test).sum())
        row[f"{method}_confusion"] = json.dumps(cm.tolist())
    return row


def aggregate(subject, folds):
    row = {
        "subject": subject, "n_folds": len(folds),
        "all_ica_converged": all(f["ica_converged"] for f in folds),
        "all_auto_flagged": all(f["auto_flagged"] for f in folds),
        "mean_frontal_abs_correlation": float(np.mean([f["frontal_abs_correlation"] for f in folds])),
    }
    for method in METHODS:
        for metric in ("accuracy", "balanced_accuracy"):
            row[f"{method}_{metric}"] = float(np.mean([f[f"{method}_{metric}"] for f in folds]))
        row[f"{method}_correct"] = sum(f[f"{method}_correct"] for f in folds)
    row["cleaned_minus_raw"] = row["cleaned_accuracy"] - row["raw_accuracy"]
    return row


def paired_summary(rows):
    raw = np.array([r["raw_accuracy"] for r in rows])
    cleaned = np.array([r["cleaned_accuracy"] for r in rows])
    d = cleaned - raw
    test = stats.ttest_rel(cleaned, raw)
    ci = stats.t.interval(.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    tol = 1e-10
    return {
        "n_subjects": len(rows), "raw_mean": float(raw.mean()),
        "cleaned_mean": float(cleaned.mean()),
        "eye_only_mean": float(np.mean([r["eye_only_accuracy"] for r in rows])),
        "cleaned_minus_raw": float(d.mean()),
        "sd_difference": float(d.std(ddof=1)),
        "ci95": [float(x) for x in ci], "t": float(test.statistic),
        "df": len(d) - 1, "p_two_sided": float(test.pvalue),
        "cleaned_lower": int((d < -tol).sum()),
        "cleaned_higher": int((d > tol).sum()),
        "ties": int((np.abs(d) <= tol).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")
    versions = {"python": platform.python_version(), "mne": mne.__version__,
                "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    rows, folds, manifest = [], [], []
    print("Versions:", versions, flush=True)
    for subject in SUBJECTS:
        raws, records = load_subject(args.data_dir, subject)
        manifest.extend(records)
        sf = [evaluate_fold(subject, raws, run) for run in RUNS]
        folds.extend(sf)
        row = aggregate(subject, sf)
        rows.append(row)
        print(f"S{subject:03d}: raw {row['raw_accuracy']:.3f}; "
              f"cleaned {row['cleaned_accuracy']:.3f}; ocular-only {row['eye_only_accuracy']:.3f}; "
              f"converged={row['all_ica_converged']}; all flagged={row['all_auto_flagged']}", flush=True)
        # Checkpoint after each complete subject.
        write_csv(args.out_dir / "subject_results.csv", rows)
        write_csv(args.out_dir / "fold_results.csv", folds)
        write_csv(args.out_dir / "recording_manifest.csv", manifest)
    clean_fits = [r for r in rows if r["all_ica_converged"] and r["all_auto_flagged"]]
    summary = {
        "versions": versions, "total_train_only_ica_fits": len(folds),
        "converged_fits": sum(f["ica_converged"] for f in folds),
        "automatically_flagged_selected_components": sum(f["auto_flagged"] for f in folds),
        "primary_cleaned_vs_raw": paired_summary(rows),
        "sensitivity_excluding_pilots": paired_summary([r for r in rows if r["subject"] not in (7, 17)]),
        "mean_balanced_accuracies": {
            method: float(np.mean([r[f"{method}_balanced_accuracy"] for r in rows]))
            for method in METHODS
        },
    }
    if len(clean_fits) > 1 and len(clean_fits) < len(rows):
        summary["sensitivity_all_converged_and_flagged"] = paired_summary(clean_fits)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
