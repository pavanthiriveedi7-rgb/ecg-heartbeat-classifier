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

TRAIN_RECORDS = [
    "101", "106", "108", "109", "112", "115", "118", "119",
    "121", "123", "124", "200", "212", "213", "219", "221",
    "222", "230", "231", "232", "233"
]
VAL_RECORDS = ["105", "111", "116", "122", "205", "213", "222"]
TEST_RECORDS = [
    "100", "103", "114", "117", "123", "209", "215",
    "220", "223", "228", "234"
]
