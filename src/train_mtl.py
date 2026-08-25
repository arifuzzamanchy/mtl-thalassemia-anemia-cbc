"""
Training script for the MTL thalassemia / anemia model.

Reproduces the training procedure reported in the paper: an 80/20
stratified split per task, uncertainty-weighted joint loss, Adam
optimization with early stopping, and a 3-seed ensemble (42, 123, 7).

Usage
-----
    python src/train_mtl.py --task1-csv processed/task1.csv \
                             --task2-csv processed/task2.csv \
                             --out-dir models
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from model import MTLModel

FEATURES = ["RBC", "MCV", "MCH", "MCHC", "WBC", "PLT"]
SEEDS = [42, 123, 7]


def prepare_splits(task1_csv, task2_csv, test_size=0.2, random_state=42):
    import pandas as pd

    df1 = pd.read_csv(task1_csv)
    df2 = pd.read_csv(task2_csv)

    X1 = df1[FEATURES].values
    y1 = df1["task1_label"].values.astype(int)
    X2 = df2[FEATURES].values
    y2 = df2["task2_label"].values.astype(int)

    X1_tr, X1_te, y1_tr, y1_te = train_test_split(
        X1, y1, test_size=test_size, stratify=y1, random_state=random_state
    )
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(
        X2, y2, test_size=test_size, stratify=y2, random_state=random_state
    )

    sc1 = StandardScaler().fit(X1_tr)
    sc2 = StandardScaler().fit(X2_tr)

    return {
        "X1_tr": sc1.transform(X1_tr), "X1_te": sc1.transform(X1_te),
        "y1_tr": y1_tr, "y1_te": y1_te,
        "X2_tr": sc2.transform(X2_tr), "X2_te": sc2.transform(X2_te),
        "y2_tr": y2_tr, "y2_te": y2_te,
        "sc1": sc1, "sc2": sc2,
    }


def train_one_seed(splits, seed, lr=1e-3, epochs=200, patience=40, batch_size=128):
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xt_tr = torch.FloatTensor(splits["X1_tr"]); yt_tr = torch.LongTensor(splits["y1_tr"])
    Xt_te = torch.FloatTensor(splits["X1_te"]); yt_te = torch.LongTensor(splits["y1_te"])
    Xa_tr = torch.FloatTensor(splits["X2_tr"]); ya_tr = torch.LongTensor(splits["y2_tr"])
    Xa_te = torch.FloatTensor(splits["X2_te"]); ya_te = torch.LongTensor(splits["y2_te"])

    loader1 = DataLoader(TensorDataset(Xt_tr, yt_tr), batch_size=batch_size, shuffle=True)
    loader2 = DataLoader(TensorDataset(Xa_tr, ya_tr), batch_size=batch_size, shuffle=True)

    cw1 = torch.FloatTensor(compute_class_weight("balanced", classes=np.unique(splits["y1_tr"]), y=splits["y1_tr"]))
    cw2 = torch.FloatTensor(compute_class_weight("balanced", classes=np.unique(splits["y2_tr"]), y=splits["y2_tr"]))

    model = MTLModel(input_dim=len(FEATURES))
    crit1 = nn.CrossEntropyLoss(weight=cw1)
    crit2 = nn.CrossEntropyLoss(weight=cw2)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)

    steps = len(loader1)
    best_score, best_state, pat = 0.0, None, 0

    for epoch in range(epochs):
        model.train()
        it1, it2 = iter(loader1), iter(loader2)
        ep_loss = 0.0
        for _ in range(steps):
            try:
                x1b, y1b = next(it1)
            except StopIteration:
                it1 = iter(loader1); x1b, y1b = next(it1)
            try:
                x2b, y2b = next(it2)
            except StopIteration:
                it2 = iter(loader2); x2b, y2b = next(it2)

            opt.zero_grad()
            o1, _ = model(x1b)
            _, o2 = model(x2b)
            l1 = crit1(o1, y1b)
            l2 = crit2(o2, y2b)
            total = model.uncertainty_loss(l1, l2)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += total.item()

        sched.step(ep_loss / steps)

        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                o1, _ = model(Xt_te)
                pr1 = torch.softmax(o1, dim=1)[:, 1].numpy()
                p1 = o1.argmax(1).numpy()
                _, o2 = model(Xa_te)
                p2 = o2.argmax(1).numpy()

            auroc = roc_auc_score(yt_te.numpy(), pr1)
            f1_t1 = f1_score(yt_te.numpy(), p1, zero_division=0)
            f1_t2 = f1_score(ya_te.numpy(), p2, average="macro", zero_division=0)
            score = (auroc + f1_t1 + f1_t2) / 3

            if score > best_score:
                best_score = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1

        if pat >= patience:
            print(f"  [seed={seed}] early stop at epoch {epoch + 1}, best_score={best_score:.4f}")
            break

    model.load_state_dict(best_state)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task1-csv", required=True)
    parser.add_argument("--task2-csv", required=True)
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    splits = prepare_splits(args.task1_csv, args.task2_csv)

    for seed in SEEDS:
        print(f"Training MTL model with seed={seed} ...")
        model = train_one_seed(splits, seed=seed)
        out_path = os.path.join(args.out_dir, f"mtl_model_seed{seed}.pt")
        torch.save(model.state_dict(), out_path)
        print(f"  saved -> {out_path}")

    print("\nDone. Ensemble prediction = average softmax across the 3 saved checkpoints.")


if __name__ == "__main__":
    main()
