# CardioScope 3D

### Inter-patient ECG heartbeat classification with explainable 1D deep learning and an interactive 3D dashboard

**Author:** Pavan Tiruveedhi &nbsp;|&nbsp; **GitHub:** [pavanthiriveedi7-rgb](https://github.com/pavanthiriveedi7-rgb)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1D%20ResNet-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-MIT--BIH-2E7D32)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-F59E0B)

> **Medical disclaimer.** This repository is a research and education project. It is not a medical device and must not be used for diagnosis, monitoring, or treatment decisions.

---

## Table of contents

1. [Problem](#problem)
2. [Approach](#approach)
3. [System architecture](#system-architecture)
4. [Evaluation protocol](#evaluation-protocol)
5. [Results](#results)
6. [Dashboard](#dashboard)
7. [Repository layout](#repository-layout)
8. [Quick start](#quick-start)
9. [Deployment](#deployment)
10. [Limitations](#limitations)
11. [Roadmap](#roadmap)
12. [References](#references)

---

## Problem

Arrhythmia screening depends on spotting rare abnormal beats among thousands of normal ones. In the MIT-BIH Arrhythmia Database, roughly 9 in 10 beats are normal. A model that always predicts "normal" scores about 90% accuracy and detects nothing, so accuracy is the wrong yardstick. This project optimizes and reports **per-class recall** and **macro-averaged metrics**, and it evaluates on **patients the model has never seen**.

## Approach

- **Data:** raw two-lead recordings from the MIT-BIH Arrhythmia Database, read with `wfdb` (360 Hz, cardiologist-annotated beats).
- **Segmentation:** a 250-sample window centered on each annotated R peak (90 samples before, 160 after).
- **Preprocessing:** 0.5-40 Hz band-pass filter, baseline-wander removal, and per-beat z-score normalization.
- **Classes:** Normal, Supraventricular, Ventricular, Fusion, and Unknown (paced, unclassifiable). Rhythm-change and signal-quality annotations are not beats and are dropped.
- **Model:** a 1D residual CNN with squeeze-and-excitation (SE) attention.
- **Imbalance handling:** balanced class weights and focal loss (gamma = 2), compared against an unweighted baseline.
- **Explainability:** occlusion sensitivity highlights the part of a beat that drove each prediction.

## System architecture

```mermaid
flowchart LR
    A[MIT-BIH recordings<br/>PhysioNet / wfdb] --> B[Beat windows<br/>250 samples]
    B --> C[Band-pass filter<br/>normalization]
    C --> D[1D ResNet + SE attention]
    D --> E[5-class probabilities]
    E --> F[Evaluation<br/>per-class recall, F1]
    E --> G[Streamlit dashboard]
    G --> H[3D heart model]
    G --> I[Beat clusters]
    G --> J[Occlusion explanations]
```

| Component | Detail |
|---|---|
| Stem | Conv1d (k=7) + BatchNorm + ReLU + MaxPool |
| Body | 4 residual blocks (64, 128, 128, 256 channels) with SE attention |
| Head | Global average pooling, dropout 0.35, linear (5 classes) |
| Optimizer | AdamW, learning rate 3e-4, weight decay 1e-4 |
| Schedule | Cosine annealing, 30 epochs |
| Selection | Best validation macro recall |

## Evaluation protocol

Random beat-level splits leak patient-specific morphology and inflate scores. This project uses an **inter-patient split** based on the de Chazal et al. protocol:

- **Development set (DS1):** used for training and validation.
- **Test set (DS2):** 21 recordings, none of which appear in training or validation.
- **Paced recordings** 102, 104, 107, and 217 are excluded.
- **Records 201 and 202** come from the same subject and are both kept in training.

Disjointness is enforced by assertions in `src/config.py`.

## Results

> **Status: pending a re-run.** An earlier run produced the preliminary numbers below, but that run used a split in which a few records appeared in more than one set, and it counted non-beat annotations as "Unknown". Both issues are fixed in this version of the code. Re-run `python train.py` and replace this table with the values from `artifacts/test_report.json`.

Preliminary numbers from the earlier run (25,362 test beats):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.98 | 0.86 | 0.91 | 23,383 |
| Supraventricular | 0.21 | 0.42 | 0.28 | 654 |
| Ventricular | 0.40 | 0.82 | 0.54 | 1,050 |
| Fusion | 0.01 | 0.37 | 0.01 | 19 |
| Unknown | 0.58 | 0.95 | 0.72 | 256 |
| Macro average | 0.43 | 0.68 | 0.49 | 25,362 |

Reading the table: macro recall matters more than the 85% accuracy figure. Fusion has very few test beats, so its precision is unstable. Expect the final inter-patient numbers to differ from this preliminary run.

## Dashboard

The Streamlit app turns the model into an inspectable tool:

- **3D heart:** an animated, labeled anatomical model with a simulated conduction pulse and a live ECG strip. Rhythm is simulated from the recording's unusual-beat rate and is illustrative, not patient-specific.
- **Beat clusters:** K-means groups beats by waveform shape. Each cluster reports size, dominant beat type, share of unusual beats, and mean confidence, shown on a 3D PCA map.
- **Beat inspector:** per-beat class probabilities and an occlusion map.
- **Data and export:** a searchable table with CSV download and a confidence threshold for human-review flags.

## Repository layout

```text
ecg-heartbeat-classifier/
├── app/streamlit_app.py        # Dashboard
├── src/
│   ├── config.py               # Constants and inter-patient split
│   ├── data_loading.py         # WFDB loading and beat windows
│   ├── preprocessing.py        # Filtering, normalization, augmentation
│   ├── dataset.py              # PyTorch dataset
│   ├── model.py                # 1D ResNet with SE attention
│   ├── training.py             # Class weights and focal loss
│   ├── evaluation.py           # Metrics and reports
│   └── explainability.py       # Occlusion sensitivity
├── notebooks/01_explore_mitbih.ipynb
├── artifacts/                  # Model weights and test report
├── train.py
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/pavanthiriveedi7-rgb/ecg-heartbeat-classifier.git
cd ecg-heartbeat-classifier
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                    # trains and writes artifacts/
streamlit run app/streamlit_app.py # run from the project root
```

Training streams records from PhysioNet. A GPU, such as a free Google Colab runtime, is recommended.

## Deployment

1. Commit the trained weights: `git add -f artifacts/best_model.pt`.
2. Open [Streamlit Community Cloud](https://share.streamlit.io) and sign in with GitHub.
3. Select this repository, branch `main`, and main file `app/streamlit_app.py`.
4. Deploy. Later pushes to `main` redeploy automatically.

## Limitations

- MIT-BIH contains 47 subjects and is enriched with rare arrhythmias, so results do not reflect real-world prevalence.
- Only the first ECG channel is used.
- Rare classes, especially Fusion, have very few test examples, so their metrics have wide uncertainty.
- No external validation on a modern clinical dataset has been performed.
- The 3D heart is illustrative and not derived from patient imaging.

## Roadmap

- Two-stage classifier: normal versus abnormal, then abnormal subtype.
- Weighted sampling and per-class decision thresholds tuned on validation data.
- Longer ECG context around each beat.
- Multiple seeds with confidence intervals.
- Probability calibration and uncertainty estimates.
- Upload-your-own-ECG support and external validation.

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. [PhysioNet: MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)
- [wfdb-python](https://github.com/MIT-LCP/wfdb-python)
- Kachuee M, Fazeli S, Sarrafzadeh M. [ECG Heartbeat Classification: A Deep Transferable Representation](https://arxiv.org/abs/1805.00794)
- [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)

## Author

**Pavan Tiruveedhi** - [github.com/pavanthiriveedi7-rgb](https://github.com/pavanthiriveedi7-rgb)

## License

Released for educational and research use. Add a `LICENSE` file (for example MIT) before reuse.
