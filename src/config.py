from pathlib import Path

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

FS = 360
WINDOW_BEFORE = 90
WINDOW_AFTER = 160
WINDOW_SIZE = WINDOW_BEFORE + WINDOW_AFTER

BANDPASS_LOWCUT = 0.5
BANDPASS_HICUT = 40.0

CLASSES = ["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}

# Inter-patient protocol (de Chazal et al.): DS1 for development, DS2 for testing.
# Paced records 102, 104, 107, 217 are excluded.
# Records 201 and 202 come from the same subject, so both are kept in the training set.
VAL_RECORDS = ['108', '116', '205', '223']
TRAIN_RECORDS = ['101', '106', '109', '112', '114', '115', '118', '119', '122', '124', '201', '203', '207', '208', '209', '215', '220', '230', '202']
TEST_RECORDS = ['100', '103', '105', '111', '113', '117', '121', '123', '200', '210', '212', '213', '214', '219', '221', '222', '228', '231', '232', '233', '234']

assert not set(TRAIN_RECORDS) & set(TEST_RECORDS)
assert not set(VAL_RECORDS) & set(TEST_RECORDS)
assert not set(TRAIN_RECORDS) & set(VAL_RECORDS)
