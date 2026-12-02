import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from src.config import CLASSES, TEST_RECORDS, TRAIN_RECORDS, VAL_RECORDS
from src.data_loading import build_beat_table, encode_labels, extract_windows
from src.dataset import ECGBeatDataset
from src.evaluation import evaluate, save_report
from src.model import ECGResNet1D
from src.training import FocalLoss, make_class_weights

def build_split(record_ids):
    X_list, y_list = [], []
    for record_id in record_ids:
        df, signal = build_beat_table(record_id)
        X_list.append(extract_windows(df, signal))
        y_list.append(encode_labels(df))
    import numpy as np
    return np.concatenate(X_list), np.concatenate(y_list)

def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_train, y_train = build_split(TRAIN_RECORDS)
    X_val, y_val = build_split(VAL_RECORDS)
    X_test, y_test = build_split(TEST_RECORDS)

    train_loader = DataLoader(ECGBeatDataset(X_train, y_train, True), batch_size=256, shuffle=True)
    val_loader = DataLoader(ECGBeatDataset(X_val, y_val), batch_size=512)
    test_loader = DataLoader(ECGBeatDataset(X_test, y_test), batch_size=512)

    model = ECGResNet1D(num_classes=len(CLASSES)).to(device)
    weights = make_class_weights(y_train, device)
    criterion = FocalLoss(weights, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    best = 0.0

    for epoch in range(30):
        model.train()
        total = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        result = evaluate(model, val_loader, device)
        macro_recall = result["report"]["macro avg"]["recall"]
        print(f"Epoch {epoch+1:02d} | loss={total/len(train_loader):.4f} | val_macro_recall={macro_recall:.4f}")
        if macro_recall > best:
            best = macro_recall
            torch.save(model.state_dict(), "artifacts/best_model.pt")

    model.load_state_dict(torch.load("artifacts/best_model.pt"))
    result = evaluate(model, test_loader, device)
    save_report(result)
    print(classification_report(
        result["targets"], result["preds"], target_names=CLASSES, zero_division=0
    ))

if __name__ == "__main__":
    run()
