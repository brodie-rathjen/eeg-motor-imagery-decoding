# Fold-safe ICA artifact investigation
**Date:** 2026-12-20  
**Status:** Completed exploratory within-subject comparison.

## Question and prediction
Does removal of a likely ocular component change motor imagery decoding accuracy when artifact identification and correction are learned exclusively from training recordings? After the initial pilots in S017 and S007, the researcher predicted a small mean decrease because the removed components may contain task-related physiological information, including possible mixed neural signal.

## Dataset and fixed method
- Same PhysioNet EEG Motor Movement/Imagery dataset as the run-wise validation analysis: S001–S020, R04/R08/R12, 64 EEG channels sampled at 160 Hz; 45 imagery trials per subject, 900 in total.
- Leave one complete recording run out. Each fold trains on two runs (30 trials), tests on the third (15 trials). All three runs are held out once per subject.
- Raw and corrected decoding: independently filter each recording 7–30 Hz, epoch 0.5–2.5 s inclusive with no baseline correction, fit CSP (4 components) and LDA within the training fold.
- Fit FastICA (20 components, seed 97, maximum iterations auto/1000) only on the training recordings, filtered separately to 1–40 Hz. Train-only frontal EEG proxies Fp1/Fp2/Fpz rank components by maximum absolute correlation. Select the highest-ranked component as in the original exploratory analysis; record detector flag and convergence status. Apply this training-derived ICA solution to training and held-out run separately, excluding that one component for the corrected decoder.
- Component-only control: extract the selected training-fitted ICA source from each run filtered to 1–30 Hz; calculate per-epoch mean and log variance, then fit LDA on the training epochs. This control has different features and filtering from CSP–LDA and is not a direct comparison of otherwise identical models.
- Primary comparison: paired subject-level mean accuracy, corrected minus raw. Fold and trial scores are not independent subjects. The paired t-test is exploratory and unadjusted. Balanced accuracy and the component-only condition are descriptive; no new permutation test was conducted.

## Findings
| Condition | Mean accuracy (20 subjects) |
|---|---:|
| Raw EEG | 60.00% |
| Ocular-associated component removed | 60.44% |
| Selected component alone | 52.78% |

Correction changed mean accuracy by +0.44 percentage points (95% paired t CI −1.09 to +1.98 pp; paired t(19)=0.61, two-sided p=0.551). Eight participants improved, six decreased, and six tied. Mean balanced accuracies were 60.01%, 60.39%, and 53.18%, respectively.

Raw run-wise scores reproduced all 20 subject scores from the earlier run-wise validation investigation exactly. S007 and S017 pilot results also reproduced exactly.

| Subject | Raw EEG | Corrected | Selected component alone |
|---|---:|---:|---:|
| S007 | 93.33% | 93.33% | 44.44% |
| S017 | 53.33% | 55.56% | 62.22% |

### Diagnostics and sensitivity analyses
- 59 of 60 ICA fits converged under the fixed settings; S005's run-12 holdout fit reached 1,000 iterations and reported non-convergence.
- The top-ranked component was automatically flagged by the frontal-proxy detector in 57 of 60 fits. S018's selected component was not automatically flagged in any fold (absolute correlations approximately 0.620–0.752). It was still removed under the fixed pilot rule; it should not be assumed to be an ocular source.
- Excluding S005 and S018 (all fits converged and all selected components flagged in the remaining 18), the paired mean difference was +0.49 pp (95% CI −1.05 to +2.04 pp; t(17)=0.68, p=0.508). The conclusion is unchanged.
- Excluding the two pilot subjects S007 and S017, mean change was +0.37 pp (95% CI −1.34 to +2.08 pp; t(17)=0.46, p=0.653), also similar.

## Interpretation
The prediction of a slight average decrease was not supported. No reliable difference was detected under the specified correction, consistent with the original artifact experiment's broad group-average finding but now under train-only ICA fitting and run-wise validation. This is not proof of equivalence, no physiological artifact contribution, or genuine motor cortical origin. The selected component may contain ocular and neural signals; residual horizontal eye movements, muscle and visual cue effects may remain. Frontal EEG channels are proxies rather than dedicated EOG measurements. Only one component was removed, and no muscle removal was attempted here. The component-only mean and selected subject scores are descriptive without a suitable permutation analysis, and do not demonstrate statistically detectable decoding from eye movements. Held-out runs do not establish generalization to independent sessions or participants.

## Reproduce
Reference implementation is ChatGPT-assisted, separate from the original repository. Source EDF files are not included.
Python 3.12.16, MNE 1.11.0, NumPy 2.3.5, SciPy 1.17.0, and scikit-learn 1.8.0 were used.
```sh
pip install -r requirements.txt
python fold_safe_ica.py --data-dir path/to/eegmmidb --out-dir results
```
CSV scores and JSON summaries are proportions; multiply by 100 to obtain percentages or percentage-point changes. Fold results contain training/test run identities, selected-component correlations, convergence and detector flags, accuracy, balanced accuracy, correct-trial counts and confusion matrices. The recording manifest includes SHA-256 hashes.
