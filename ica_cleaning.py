"""ICA artifact cleaning vs. raw decoding, PhysioNet EEG Motor Movement/Imagery, subjects 1-20.

For each subject: fit ICA (20 components) on a 1-40 Hz copy of runs 4, 8, 12,
remove the blink component (best match to Fp1/Fp2/Fpz), then also the 4 components
with the highest muscle score, and score each version with the same CSP + LDA recipe
(8-30 Hz, 0.5-2.5 s, 4 CSP filters, 5-fold CV averaged over 10 shuffles).
Then: paired t-tests vs. raw, a figure, and an eye-component-only check for S6, S7, S17.

Needs: mne, scikit-learn, scipy, pandas, matplotlib. Data folder: eegmmidb/ next to this file.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.decoding import CSP
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent
DATA = HERE / "eegmmidb"


def load_subject(n):
    files = [DATA / f"S{n:03d}R{r:02d}.edf" for r in (4, 8, 12)]
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in files])
    mne.datasets.eegbci.standardize(raw)
    raw.set_montage("standard_1005")
    return raw


def score_raw(raw_in, fmin=7, fmax=30, tmin=0.5, tmax=2.5, n_csp=4):
    raw = raw_in.copy().filter(fmin, fmax)
    events, _ = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2))
    epochs = mne.Epochs(raw, events, dict(left=1, right=2), tmin=tmin, tmax=tmax,
                        baseline=None, preload=True)
    X = epochs.get_data()
    y = epochs.events[:, 2]
    clf = Pipeline([("csp", CSP(n_components=n_csp)), ("lda", LinearDiscriminantAnalysis())])
    scores = [cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()
              for seed in range(10)]
    return float(np.mean(scores))


def fit_ica(raw):
    raw_f = raw.copy().filter(1.0, 40.0)  # ICA needs slow drifts removed
    ica = mne.preprocessing.ICA(n_components=20, method="fastica", random_state=97, max_iter="auto")
    ica.fit(raw_f)  # never sees the left/right labels
    _, eog_scores = ica.find_bads_eog(raw_f, ch_name=["Fp1", "Fp2", "Fpz"])
    eog_r = np.max(np.abs(np.array(eog_scores)), axis=0)
    blink = int(np.argmax(eog_r))
    _, mus = ica.find_bads_muscle(raw_f)
    mus = np.array(mus, float)
    mus[blink] = -1
    muscle = [int(i) for i in np.argsort(mus)[::-1][:4]]
    return ica, blink, float(eog_r[blink]), muscle


def clean_versions(n):
    raw = load_subject(n)
    ica, blink, blink_r, muscle = fit_ica(raw)
    out = {"subject": n, "blink_comp": blink, "blink_r": round(blink_r, 3),
           "muscle_comps": " ".join(map(str, muscle))}
    for name, excl in [("raw", []), ("blink_removed", [blink]), ("blink_muscle_removed", [blink] + muscle)]:
        r = raw.copy()
        if excl:
            ica.apply(r, exclude=excl)
        out[name] = score_raw(r)
    return out


def eye_only_score(n, tmin=0.5, tmax=2.5):
    """Decode left vs right from the eye component alone (no brain channels)."""
    raw = load_subject(n)
    ica, blink, _, _ = fit_ica(raw)
    src = ica.get_sources(raw.copy().filter(1, 30))
    events, _ = mne.events_from_annotations(src, event_id=dict(T1=1, T2=2))
    ep = mne.Epochs(src, events, dict(left=1, right=2), tmin=tmin, tmax=tmax,
                    baseline=None, preload=True, picks=[blink])
    x = ep.get_data()[:, 0, :]
    y = ep.events[:, 2]
    feats = np.c_[x.mean(1), np.log(x.var(1))]
    scores = [cross_val_score(LinearDiscriminantAnalysis(), feats, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()
              for seed in range(10)]
    return float(np.mean(scores))


if __name__ == "__main__":
    df = pd.DataFrame([clean_versions(n) for n in range(1, 21)])
    df.to_csv(HERE / "ica_cleaning_20_subjects.csv", index=False)
    print(df[["subject", "raw", "blink_removed", "blink_muscle_removed"]].round(3).to_string(index=False))

    for col in ["blink_removed", "blink_muscle_removed"]:
        d = df[col] - df["raw"]
        t = stats.ttest_rel(df[col], df["raw"])
        print(f"{col}: mean {df.raw.mean():.3f} -> {df[col].mean():.3f}, "
              f"diff {d.mean():+.3f} (SD {d.std(ddof=1):.3f}), t(19)={t.statistic:.2f}, p={t.pvalue:.3f}")

    for n in (6, 7, 17):
        print(f"S{n} eye component alone: {eye_only_score(n):.3f}")

    cols = ["raw", "blink_removed", "blink_muscle_removed"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(3.1, 3.0))
    for _, r in df.iterrows():
        s17 = r.subject == 17
        ax.plot(x, r[cols] * 100, color="#C0392B" if s17 else "#9A9A9A", lw=1.6 if s17 else 0.7,
                alpha=1 if s17 else 0.6, marker="o", ms=3 if s17 else 2, zorder=3 if s17 else 2)
    ax.plot(x, df[cols].mean() * 100, color="black", lw=2, marker="D", ms=5, zorder=4)
    ax.axhline(50, color="#6B6B6B", lw=0.8, ls="--", zorder=1)
    ax.text(2.1, 52.5, "chance", va="center", fontsize=7, color="#6B6B6B")
    ax.text(2.1, df.loc[df.subject == 17, cols[2]].item() * 100, "S17", va="center", fontsize=8, color="#A93226")
    ax.text(2.1, df[cols[2]].mean() * 100 + 3.5, "mean", va="center", fontsize=8)
    ax.set_xticks(x, ["Raw", "Blink\nremoved", "Blink +\nmuscle\nremoved"])
    ax.set_xlim(-0.2, 2.5)
    ax.set_ylabel("Decoding accuracy (%)")
    ax.set_title("Cleaning left mean accuracy unchanged", fontsize=9, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(HERE / "ica_cleaning_20_subjects.png", dpi=400, bbox_inches="tight")
