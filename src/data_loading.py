import wfdb
import numpy as np
import pandas as pd

from src.config import CLASS_TO_ID, WINDOW_AFTER, WINDOW_BEFORE

SYMBOL_TO_CLASS = {
    "N": "Normal", "L": "Normal", "R": "Normal", "e": "Normal", "j": "Normal",
    "A": "Supraventricular", "a": "Supraventricular",
    "J": "Supraventricular", "S": "Supraventricular",
    "V": "Ventricular", "E": "Ventricular",
    "F": "Fusion",
    "/": "Unknown", "f": "Unknown", "Q": "Unknown",
}


def load_record(record_id, local_dir=None):
    if local_dir:
        record = wfdb.rdrecord(f"{local_dir}/{record_id}")
        annotation = wfdb.rdann(f"{local_dir}/{record_id}", "atr")
    else:
        record = wfdb.rdrecord(record_id, pn_dir="mitdb")
        annotation = wfdb.rdann(record_id, "atr", pn_dir="mitdb")
    return record, annotation


def build_beat_table(record_id, local_dir=None):
    record, annotation = load_record(record_id, local_dir)
    signal = record.p_signal[:, 0]
    rows = []

    for i, (center, symbol) in enumerate(zip(annotation.sample, annotation.symbol)):
        # Skip non-beat annotations such as rhythm changes and signal-quality markers.
        if symbol not in SYMBOL_TO_CLASS:
            continue
        start = int(center - WINDOW_BEFORE)
        end = int(center + WINDOW_AFTER)
        if start < 0 or end >= len(signal):
            continue
        rows.append({
            "record_id": record_id,
            "beat_index": i,
            "center_sample": int(center),
            "symbol": symbol,
            "label": SYMBOL_TO_CLASS[symbol],
            "start": start,
            "end": end,
        })

    return pd.DataFrame(rows), signal


def extract_windows(df, signal):
    return np.stack([
        signal[row.start:row.end].astype(np.float32)
        for row in df.itertuples(index=False)
    ])


def encode_labels(df):
    return df["label"].map(CLASS_TO_ID).to_numpy()
