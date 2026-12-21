# Posterior electrode decoding and potential visual confounds

Exploratory analysis of S001–S020, runs 04, 08, 12 (900 trials). Hypothesis: posterior decoding exceeds nominal chance but is weaker than sensorimotor decoding. Six posterior channels (O1, O2, PO3, PO4, PO7, PO8) were fixed before execution. The previous electrode-subset script was extended with this group; all four groups were rerun with identical 7–30 Hz run-level filtering, 0.5–2.5 s epochs, four CSP components, LDA and leave-one-run-out validation. All prior subject-level accuracy and balanced accuracy values reproduced exactly.

Mean accuracy: posterior 57.11%, sensorimotor 60.56%, frontal 52.56%, all channels 60.00%. Posterior versus nominal 50%: one-sample t(19)=3.402, p=.00299, 95% CI 52.74–61.49%. Sensorimotor minus posterior: 3.44 percentage points, paired t(19)=1.012, p=.324, 95% CI −3.68 to 10.57 points. Tests are two-sided, exploratory and unadjusted; the nominal chance comparison is not a label-permutation test. Posterior decoding does not establish visual origin; volume conduction, attention, motor imagery and other cue-related activity remain possible explanations. No frequency-specific mechanism was tested.

## Reproduce

Use Python 3.13.5 and the listed dependencies. Supply canonical EDF filenames in the data directory. Raw data are not included.

```sh
pip install -r requirements.txt
python visual_confounds.py --data-dir path/to/eegmmidb --out-dir results
```

The script retains earlier comparisons for reference; the new primary comparison is `primary_sensorimotor_vs_posterior` in summary.json. Accuracy values in CSV and JSON are fractions. Analysis implemented with ChatGPT assistance.
