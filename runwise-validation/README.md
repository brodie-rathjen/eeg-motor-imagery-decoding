# Run-wise Validation
**Date:** 2026-12-20  
**Status:** Complete; exploratory within-subject validation comparison.

## Question and prediction
Does a fixed CSP–LDA motor imagery decoder lose accuracy when evaluated on an unseen recording run? The researcher's prediction was lower accuracy because random trial splits may share run-specific patterns. The fixed-size comparison to repeated random three-fold CV was introduced before the pilot was scored to control the number of training trials. A paired analysis across subjects is exploratory; it was not formally preregistered.

## Dataset and preprocessing
- PhysioNet EEG Motor Movement/Imagery dataset, subjects S001–S020, runs R04/R08/R12.
- 60 unique files; 7 byte-identical duplicate uploads ignored. All 60 unique files have distinct SHA-256 hashes (see manifest).
- 64 channels, 160 Hz; T1 and T2 are the left/right imagery classes for these runs. 15 epochs/run, 45/subject, 900 retained total.
- Filter each recording separately at 7–30 Hz; epochs 0.5–2.5 s inclusive (321 samples); no baseline correction.
- Same CSP (4 components) and LDA pipeline in all methods; fitted within every fold. No ICA or tuning.
- Random stratified 5-fold CV: 10 fixed seeds 0–9, 36 training trials and 9 test trials/fold.
- Random stratified 3-fold CV: the same 10 seeds, 30 training trials and 15 test trials/fold.
- Leave-one-run-out: train on two complete runs, test on the third; 30 training trials and 15 test trials/fold; three folds.
- Mean accuracy is computed per subject, then across subjects; paired statistics treat subject (not fold or epoch) as the analysis unit.

## Results
| Validation | Mean accuracy |
|---|---:|
| Random 5-fold | 58.72% |
| Random 3-fold | 56.31% |
| Leave-one-run-out | 60.00% |

The original random 5-fold raw scores were reproduced for all 20 subjects against the repository's saved ICA-results CSV.

- Primary matched-size comparison (leave-one-run-out minus random 3-fold): +3.69 percentage points; 95% paired t CI +0.33 to +7.05 pp; paired t(19)=2.30, two-sided p=0.033 (unadjusted); 13 higher, 7 lower.
- Comparison to original random 5-fold: +1.28 pp; 95% CI −2.10 to +4.65 pp; t(19)=0.79, p=0.438; 11 higher, 9 lower.
- Sensitivity check excluding the first two pilot subjects: matched-size difference +4.40 pp, 95% CI +0.89 to +7.90 pp; t(17)=2.64, two-sided p=0.017 (unadjusted). This is supportive of the observed direction but does not constitute an independent replication.
- S007 scored 93.33% on held-out runs, versus 97.33% with the original random 5-fold CV.

## Interpretation and limitations
The results do not support the prediction of lower mean accuracy with run-wise validation on this cohort; the matched-size comparison points in the opposite direction. This does not prove run-specific effects are absent, and individual responses vary. Stratification, run composition, and partition variability differ between validation methods. With only 45 trials and three runs per subject, uncertainty remains. These exploratory paired t-tests assume approximately appropriate subject-level difference distributions and are uncorrected for multiple comparisons. No new permutation test was performed; this analysis does not establish above-chance accuracy or motor-cortical origin for individual subjects. Held-out runs are not the same as held-out sessions or subjects. Cue-correlated artifacts remain possible.

## Reproducing the analysis
Reference code (ChatGPT-assisted) is separate from the repository, for inspection and learning. The original repository was not modified. Original EDF files are required and not included.
Place canonical recordings S001R04.edf through S020R12.edf in a data directory, with the three imagery runs per subject; no other runs are required.

Python 3.12.16, MNE 1.11.0, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 were used.
```sh
pip install -r requirements.txt
python runwise_validation.py --data-dir path/to/eegmmidb --out-dir results
```

The bundle contains subject-level and fold-level CSVs, a SHA-256 recording manifest, exact summary statistics (JSON), and executable analysis code. Scores in CSV/JSON are proportions; multiply by 100 for percentages or percentage-point differences.

## Suggested next experiment
Investigate physiological origin of the decoded signal using run-wise held-out evaluation, a prespecified ocular control and fold-safe ICA (fit and select components using training recordings only). Avoid interpreting artifact removal as causal proof or assuming all participants respond the same way.
