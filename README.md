# Detecting Myocardial Infarction from Raw 12-Lead ECGs

A deep learning model that reads a raw 10-second, 12-lead ECG and estimates the probability that it shows a myocardial infarction (MI, heart attack). Built in PyTorch on the public PTB-XL dataset and evaluated the way a clinical tool should be judged: discrimination, sensitivity at a fixed specificity, calibration, subgroup performance and explainability.

> **Research prototype, not a medical device.** Not validated for clinical use.

## Results (held-out test set, fold 10, n = 2,198 ECGs, 550 MIs)

| Metric | Result |
| --- | --- |
| AUROC | **0.911** (95% CI 0.897–0.924, 1,000-sample bootstrap) |
| Sensitivity at 90% target specificity | **74.0%** sensitivity, **89.4%** specificity (threshold chosen on validation) |
| Calibration (Brier score) | 0.221 raw → **0.099** after Platt scaling (base-rate baseline: 0.188) |
| Mean predicted risk vs. observed | 0.252 vs. 0.250 after calibration |

**Subgroup AUROC**

| Group | n | MIs | AUROC |
| --- | --- | --- | --- |
| sex = 0 | 1,132 | 297 | 0.927 |
| sex = 1 | 1,066 | 253 | 0.890 |
| age < 60 | 925 | 120 | 0.943 |
| age ≥ 60 | 1,273 | 430 | 0.880 |

![ROC and calibration](results.png)
![Calibration before and after Platt scaling](calibration.png)

## Methodology

| Stage | What I did | Why |
| --- | --- | --- |
| Data | PTB-XL v1.0.3: 21,799 ECGs from 18,869 patients, 100 Hz version (12 × 1,000 samples) | Public, cardiologist-labeled benchmark; results comparable to published work |
| Labels | MI = 1 if any diagnostic SCP code maps to the MI superclass; all other ECGs (normal and other abnormalities) = 0. 5,469 positives (25.1%) | Realistic task: separate MI from normal *and* from other pathologies |
| Splits | Official stratified folds: 1–8 train (17,418), 9 validation (2,183), 10 test (2,198). Verified zero patient overlap between splits | Prevents patient-identity leakage; folds 9–10 have extra human label review |
| Preprocessing | Zero-phase 0.5–40 Hz Butterworth bandpass (`filtfilt`); per-lead standardization with training-set statistics only | Removes baseline wander and high-frequency noise without shifting the ST segment; no normalization leakage |
| Model | 1D ResNet, ~1.96M parameters: stem conv → 4 residual stages → global average pooling → linear | Convolutions detect waveform features anywhere in time; leads as channels let filters combine evidence across leads |
| Training | Weighted binary cross-entropy (pos_weight ≈ 3), AdamW, one-cycle LR, batch 64, light amplitude/noise augmentation, early stopping on validation AUROC | Counters 1:3 class imbalance; early stopping kept epoch 9 (val AUROC 0.923) as validation began to decline from overfitting |
| Calibration | Platt scaling fitted on validation logits (a = 0.673, b = −2.403) | Class weighting inflated raw probabilities; correction preserves ranking (AUROC unchanged) |
| Explainability | Gradient × input saliency per lead | Checks the model attends to clinically relevant leads and waveform segments |

### Explainability example

On a high-confidence test case labeled anteroseptal MI with left anterior fascicular block (`ASMI`, `LAFB`), the model's attention was highest in V3 (anteroseptal) and in I and aVL (where LAFB is most visible).

![Saliency map](saliency.png)

## Limitations

1. **Single source.** PTB-XL comes from one institution in Germany with a limited range of ECG devices; performance on other populations and machines is unknown.
2. **Labels are ECG-report diagnoses**, not confirmed by troponin, angiography or outcomes. Many MI codes describe prior or age-indeterminate infarcts, so the model detects *evidence of infarction*, not an acute heart attack in progress.
3. **Retrospective only.** Not compared head-to-head with clinicians or tested prospectively.
4. **Limited fairness analysis.** Only age and sex are available (no race/ethnicity). Performance is lower in patients ≥ 60 (0.880 vs 0.943), likely because co-existing abnormalities make MI harder to separate. Subgroup differences need their own confidence intervals.
5. **Explainability is illustrative.** Saliency shows sensitivity, not causation, and has so far been inspected on individual cases rather than aggregated by infarct location.

## Next steps

- Aggregate saliency by infarct location across the full test set
- 500 Hz input and the 5-superclass multi-label task
- External validation on an independent dataset
- Phase 2: predicting 1-year mortality after MI using MIMIC-IV-ECG linked to hospital outcomes

## Reproduce

```bash
conda create -n ecg python=3.11 -y && conda activate ecg
pip install -r requirements.txt
# Download PTB-XL v1.0.3 from https://physionet.org/content/ptb-xl/1.0.3/ and unzip to ./ptb-xl
python load_data.py    # read all ECGs -> X100.npy
python labels.py       # MI labels -> labels.csv
python split.py        # check patient-level folds
python prepare.py      # filter + normalize -> X_/y_{train,val,test}.npy
python dataset.py      # check batches
python model.py        # check model shapes
python train.py        # train -> best.pt
python evaluate.py     # test metrics -> results.png
python calibrate.py    # Platt scaling -> platt.npy, calibration.png
python saliency.py     # explainability -> saliency.png
```

Trained on an Apple Silicon Mac (PyTorch MPS backend), about 9 seconds per epoch.

## Data and citation

PTB-XL is available on PhysioNet. If you use it, cite:

- Wagner, P., Strodthoff, N., Bousseljot, R.-D., et al. *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data 7, 154 (2020).
- Goldberger, A. L., et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), e215–e220 (2000).

The dataset is not included in this repository.
