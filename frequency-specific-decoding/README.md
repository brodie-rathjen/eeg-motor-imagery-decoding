# Frequency-specific decoding

Exploratory comparison of posterior alpha (8–12 Hz) versus beta (13–30 Hz), with sensorimotor comparison secondary and 7–30 Hz reference. S11 is a previously selected illustrative case. ChatGPT implemented and executed the analysis.

20 subjects, 60 EDFs, 900 trials; runs 4/8/12. Each run filtered independently using MNE defaults; epochs 0.5–2.5 s, no baseline correction; four CSP components and LDA fitted on training runs only. Six channels per region: FC3/FC4/C3/C4/CP3/CP4 and O1/O2/PO3/PO4/PO7/PO8. Three leave-one-run-out folds per condition. All 360 fold scores saved. Reference accuracies matched the preceding visual-confounds analysis for every subject in both regions.

| Band | Sensorimotor | Posterior |
|---|---:|---:|
| 7–30 Hz | 60.56% | 57.11% |
| 8–12 Hz | 60.67% | 56.44% |
| 13–30 Hz | 57.67% | 54.78% |

Posterior alpha minus beta: +1.67 pp, 95% CI −4.93 to +8.26 pp, paired t(19)=0.529, p=0.603. Secondary sensorimotor comparison: +3.00 pp, p=0.107. S11 posterior alpha 73.33%, beta 66.67%, reference 77.78%. Tests two-sided and unadjusted. No new permutation tests. Unequal bandwidths and filter transition bands limit spectral attribution. No source localization or proof of visual attention. Nonsignificance does not establish equivalence.

## Reproduce

Install requirements and supply canonical EDF filenames in one directory. Raw recordings not included.

```sh
pip install -r requirements.txt
python frequency_specific_decoding.py --data-dir /path/to/edf --out-dir results
```
