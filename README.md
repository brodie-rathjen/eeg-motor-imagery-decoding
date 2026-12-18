# Decoding imagined hand movements from EEG

Can a simple decoder tell whether someone is *imagining* moving their left or right hand, using only scalp EEG?

![Mu-band ERD at C3 and C4 for left vs right fist imagery](mu_erd_c3_c4.png)

## Data
[PhysioNet EEG Motor Movement/Imagery dataset](https://physionet.org/content/eegmmidb/1.0.0/) (public): 64 channels, 160 Hz. Runs 4, 8 and 12, in which subjects imagine opening and closing the left or right fist. Subjects 1 and 2 so far, 45 trials each (23 left, 22 right).

## Method
- **Signal:** imagined movement weakens the 8–12 Hz mu rhythm over the opposite motor cortex (event-related desynchronization, ERD), so left-hand imagery shows up at electrode C4 and right-hand imagery at C3.
- **Decoder:** band-pass filter → Common Spatial Patterns (CSP) → log power → Linear Discriminant Analysis (LDA).
- **Evaluation:** 5-fold cross-validation, repeated over 10 different shuffles of the trials and averaged; a 200-shuffle permutation test for chance level.

## Results
| | Settings | Accuracy |
|---|---|---|
| Subject 1, untuned | 7–30 Hz, 0.5–2.5 s, 4 CSP filters | 66% |
| Subject 1, tuned | 8–12 Hz, 0.5–4 s, 2 CSP filters | 78% |
| Subject 2, untuned | 7–30 Hz, 0.5–2.5 s, 4 CSP filters | 88% |
| Subject 2, subject 1's tuned recipe | 8–12 Hz, 0.5–4 s, 2 CSP filters | 89% |

## Results across 20 subjects
![Accuracy for all 20 subjects](all_subjects.png) 
I ran the same decoder (CSP + LDA, 7-30 Hz, 0.5-2.5s, 4 filters) on subjects 1-20 without changing any settings. The average accuracy was 58.7%, compared with 50% chance. Only 2 of 20 subjects decoded above 70%, while 12 scored under 60%, near chance, which means performance depends heavily on the person, and this simple decoder only works well for a few people.

## What I learned
- **Data leakage:** I chose subject 1's settings using the same trials I scored them on, so part of the jump from 66% to 78% may be luck rather than a better method.
- **Cross-subject testing:** an untuned decoder already scored 88% on subject 2, so one high score says more about the person than the method. A pipeline has to be tested, unchanged, across many subjects.
- **Frequency choice matters:** a broad 1–40 Hz band fell to chance (50%) because slow waves and eye blinks swamp the mu signal.

## Next steps
- Ran subject 1's tuned recipe on all 20 subjects and compare it with the default.
- Benchmark on BCI Competition IV dataset 2a.

## Code
[`eeg_motor_imagery_day1.ipynb`](eeg_motor_imagery_day1.ipynb): every step with its outputs. To run it yourself, download the `.edf` files from PhysioNet and change the file path in the first code cell. Requires `mne`, `scikit-learn`, `scipy` and `matplotlib`.

## How this was made
I used Claude (an AI assistant) as a tutor and coding partner. Claude wrote
the code for the first notebook (subjects 1 and 2); I chose the experiments,
made predictions before each tuning round, and interpreted the results.
I wrote the 20-subject analysis and its chart myself, including the decoder function, the loop over subjects and the chart: see 'eeg_20_subjects.py'. By the time this repository is complete, all of the code will be written by me. 
