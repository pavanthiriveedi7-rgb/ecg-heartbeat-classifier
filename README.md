# ECG Arrhythmia Screening — Advanced 1D CNN

A research prototype that reads MIT-BIH Arrhythmia Database ECG recordings, segments annotated heartbeats, classifies them into Normal / Supraventricular / Ventricular / Fusion / Unknown, and provides a Streamlit dashboard with per-beat predictions, confidence, explainability, and CSV export.

**Important:** This is not a medical device and must not be used for clinical diagnosis.

## Features

- Raw MIT-BIH loading with `wfdb`
- R-peak-centered 250-sample windows at 360 Hz
- Patient-wise train/validation/test split
- Bandpass filtering, baseline-wander removal, per-window normalization
- Noise, shift, and scale augmentation
- 1D residual CNN with Squeeze-and-Excitation attention
- Class-weighted cross-entropy and focal loss
- Per-class recall, precision, F1, macro-F1, confusion matrix
- Occlusion-based explainability
- Streamlit UI with waveform preview and downloadable predictions

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Download MIT-BIH

Either let the code stream records from PhysioNet:

```python
wfdb.rdrecord("100", pn_dir="mitdb")
```

or download the database locally and pass its directory to `build_beat_table(record_id, local_dir="path/to/mitdb")`.

## Train

```bash
python train.py
```

## Launch dashboard

```bash
streamlit run app/streamlit_app.py
```

## Ethical and evaluation notes

- Use patient-level splits; random beat splits leak patient-specific signal patterns.
- Report per-class recall, not overall accuracy alone.
- Keep `Q` and non-beat annotations separate from ventricular beats.
- Validate externally before any real-world use.

- By **Pavan Tiruveedhi**
