"""Relate class-dependent C3/C4 mu-band ERD to fixed run-wise decoding scores.

Run: python mu_erd_lateralization.py --data-dir path/to/eegmmidb --out-dir results
Original recordings and repository are not modified.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import scipy
from scipy import stats

RUNS = (4, 8, 12)
SUBJECTS = range(1, 21)
N_PERMUTATIONS = 10000
PERMUTATION_SEED = 2026


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_subject(data_dir, subject, expected_hashes):
    trials, labels, groups = [], [], []
    for run in RUNS:
        path = data_dir / f"S{subject:03d}R{run:02d}.edf"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected_hashes[path.name], f"Recording mismatch: {path.name}"
        raw = mne.io.read_raw_edf(path, preload=True)
        mne.datasets.eegbci.standardize(raw)
        assert len(raw.ch_names) == 64 and raw.info["sfreq"] == 160
        # Same mu-band Hilbert-power method as the initial notebook.
        mu = raw.pick(["C3", "C4"]).filter(8, 12).apply_hilbert(envelope=True)
        assert mu.ch_names == ["C3", "C4"]
        events, _ = mne.events_from_annotations(mu, event_id={"T1": 1, "T2": 2})
        ep = mne.Epochs(mu, events, event_id={"left": 1, "right": 2},
                        tmin=-2.0, tmax=2.5, baseline=None, preload=True)
        power = ep.get_data() ** 2
        assert power.shape == (15, 2, 721) and np.isfinite(power).all()
        trials.append(power)
        labels.append(ep.events[:, 2])
        groups.append(np.full(15, run))
    return np.concatenate(trials), np.concatenate(labels), np.concatenate(groups), ep.times


def erd_for_window(power, times, baseline):
    """Per-trial power change (%) relative to the chosen pre-cue window."""
    b = (times >= baseline[0]) & (times < baseline[1])
    w = (times >= 0.5) & (times <= 2.5)
    base = power[:, :, b].mean(axis=2)
    task = power[:, :, w].mean(axis=2)
    assert np.isfinite(base).all() and (base > 0).all()
    return 100 * (task / base - 1)


def lateralization(erd, labels):
    # Average within each class before combining to give both classes equal weight.
    left = erd[labels == 1].mean(axis=0)
    right = erd[labels == 2].mean(axis=0)
    left_lat = left[0] - left[1]  # left hand: C4 contra, C3 ipsi.
    right_lat = right[1] - right[0]  # right hand: C3 contra, C4 ipsi.
    return {
        "left_C3_erd_pct": float(left[0]), "left_C4_erd_pct": float(left[1]),
        "right_C3_erd_pct": float(right[0]), "right_C4_erd_pct": float(right[1]),
        "left_lateralization_pp": float(left_lat), "right_lateralization_pp": float(right_lat),
        "mean_lateralization_pp": float((left_lat + right_lat) / 2),
    }


def correlate(x, y):
    """Spearman rank correlation and two-sided Monte Carlo permutation p."""
    x, y = np.asarray(x), np.asarray(y)
    xr, yr = stats.rankdata(x), stats.rankdata(y)
    xr, yr = (xr - xr.mean()), (yr - yr.mean())
    denom = np.linalg.norm(xr) * np.linalg.norm(yr)
    assert denom > 0
    rho = float(np.dot(xr, yr) / denom)
    rng = np.random.default_rng(PERMUTATION_SEED)
    extreme = 0
    for _ in range(N_PERMUTATIONS):
        null = np.dot(xr, rng.permutation(yr)) / denom
        extreme += abs(null) >= abs(rho) - 1e-12
    return {"n": len(x), "spearman_rho": rho,
            "permutation_p_two_sided": (extreme + 1) / (N_PERMUTATIONS + 1),
            "n_permutations": N_PERMUTATIONS, "seed": PERMUTATION_SEED}


def plot(rows, summary, path):
    x = [r["primary_mean_lateralization_pp"] for r in rows]
    earlier = [r["earlier_baseline_mean_lateralization_pp"] for r in rows]
    y = [100 * r["sensorimotor_accuracy"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    for ax, values, title, key in [
        (axes[0], x, "Primary baseline (−1 to 0 s)", "primary_sensorimotor"),
        (axes[1], earlier, "Earlier baseline (−2 to −1 s)", "sensitivity_earlier_baseline_sensorimotor"),
    ]:
        ax.axvline(0, color="#777777", lw=1, ls=":")
        ax.axhline(50, color="#777777", lw=1, ls="--")
        ax.scatter(values, y, color="#277da1", alpha=0.85, s=42, edgecolors="white", linewidths=0.5, zorder=3)
        for row, xp, yp in zip(rows, values, y):
            if row["subject"] in (7, 17):
                ax.scatter(xp, yp, color="#b55331", s=57, edgecolors="white", zorder=4)
                ax.annotate(f"S{row['subject']:02d}", (xp, yp), xytext=(5, 5),
                            textcoords="offset points", fontsize=9, color="#80371f")
        stat = summary[key]
        ax.set_title(f"{title}\nSpearman ρ = {stat['spearman_rho']:.2f}, "
                     f"permutation p = {stat['permutation_p_two_sided']:.3f}", fontsize=11)
        ax.set_xlabel("Mu power-change lateralization (percentage points)\nPositive = lower contralateral power change")
        ax.grid(alpha=0.16)
        ax.set_ylim(25, 102)
    axes[0].set_ylabel("Sensorimotor decoding accuracy on unseen runs (%)")
    fig.suptitle("Mu rhythm lateralization and decoding: baseline sensitivity (n = 20)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=Path(__file__).with_name("electrode_subset_scores.csv"))
    parser.add_argument("--reference-manifest", type=Path, default=Path(__file__).with_name("electrode_subset_recording_manifest.csv"))
    args=parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")
    scores={int(r["subject"]):r for r in read_csv(args.scores)}
    expected={r["file"]:r["sha256"] for r in read_csv(args.reference_manifest)}
    assert set(scores)==set(SUBJECTS) and len(expected)==60
    rows, trial_rows=[],[]
    for subject in SUBJECTS:
        power,y,g,t=load_subject(args.data_dir,subject,expected)
        assert power.shape[0]==45 and set(y)=={1,2}
        primary=erd_for_window(power,t,(-1.0,0.0))
        earlier=erd_for_window(power,t,(-2.0,-1.0))
        row={"subject":subject,"left_trials":int((y==1).sum()),"right_trials":int((y==2).sum())}
        for method, erd in [("primary",primary),("earlier_baseline",earlier)]:
            row.update({f"{method}_{k}":v for k,v in lateralization(erd,y).items()})
        for k in ("all_channels_accuracy","sensorimotor_accuracy","frontal_accuracy"):
            row[k]=float(scores[subject][k])
        rows.append(row)
        for i in range(len(y)):
            trial_rows.append({"subject":subject,"run":int(g[i]),"trial_in_run":int((g[:i+1]==g[i]).sum()),
                               "class":"left" if y[i]==1 else "right",
                               "primary_C3_erd_pct":float(primary[i,0]),"primary_C4_erd_pct":float(primary[i,1]),
                               "earlier_C3_erd_pct":float(earlier[i,0]),"earlier_C4_erd_pct":float(earlier[i,1])})
        print(f"S{subject:03d}: lateralization {row['primary_mean_lateralization_pp']:+.2f} pp; "
              f"sensorimotor accuracy {row['sensorimotor_accuracy']:.3f}",flush=True)
    write_csv(args.out_dir/"subject_results.csv",rows)
    write_csv(args.out_dir/"trial_erd.csv",trial_rows)
    x=[r["primary_mean_lateralization_pp"] for r in rows]
    ex=[r["earlier_baseline_mean_lateralization_pp"] for r in rows]
    ys=[r["sensorimotor_accuracy"] for r in rows]
    ya=[r["all_channels_accuracy"] for r in rows]
    summary={
        "versions":{"python":platform.python_version(),"mne":mne.__version__,
                    "numpy":np.__version__,"scipy":scipy.__version__,"matplotlib":matplotlib.__version__},
        "n_subjects":len(rows),"n_trials":len(trial_rows),
        "primary_sensorimotor":correlate(x,ys),
        "secondary_all_channels":correlate(x,ya),
        "sensitivity_earlier_baseline_sensorimotor":correlate(ex,ys),
        "mean_lateralization_pp":float(np.mean(x)),
        "number_positive_lateralization":sum(v>0 for v in x),
        "mean_earlier_lateralization_pp":float(np.mean(ex)),
    }
    (args.out_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    plot(rows,summary,args.out_dir/"lateralization_accuracy.png")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
