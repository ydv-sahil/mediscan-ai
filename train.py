"""
MediScan AI - training script (transfer learning, ResNet-18).

    python train.py brain       # brain tumor MRI classifier
    python train.py ecg         # ECG image classifier
    python train.py ecg --epochs 20

Saves models/<task>_model.pt and results/<task>_* (metrics, confusion matrix, curves).
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from mediscan_core import (MODELS_DIR, RESULTS_DIR, TASKS, augment, build_cache,
                           build_model, list_samples, normalize, seed_everything)


def batches(x, y, bs, shuffle):
    idx = torch.randperm(len(y)) if shuffle else torch.arange(len(y))
    for i in range(0, len(y), bs):
        j = idx[i:i + bs]
        yield x[j], y[j]


@torch.no_grad()
def evaluate(model, x, y, bs=64):
    model.eval()
    probs = []
    for xb, _ in batches(x, y, bs, False):
        probs.append(torch.softmax(model(normalize(xb)), 1))
    probs = torch.cat(probs)
    return probs, (probs.argmax(1) == y).float().mean().item()


def plot_confusion(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    cfg = TASKS[args.task]
    epochs = args.epochs or cfg["epochs"]
    seed_everything(42)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    t0 = time.time()
    splits = list_samples(args.task)
    data = {s: build_cache(args.task, s, splits[s]) for s in splits}
    for s, (x, y) in data.items():
        print(f"{s:5s}: {len(y):5d} images  per-class={np.bincount(y.numpy(), minlength=len(cfg['classes'])).tolist()}")
    print(f"data ready in {time.time() - t0:.0f}s")

    xtr, ytr = data["train"]
    model = build_model(len(cfg["classes"]))
    # class-balanced loss weights (ECG classes are mildly imbalanced)
    counts = torch.bincount(ytr, minlength=len(cfg["classes"])).float()
    crit = nn.CrossEntropyLoss(weight=counts.sum() / (len(counts) * counts), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = epochs * ((len(ytr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)

    hist, best = {"train_loss": [], "train_acc": [], "val_acc": []}, -1
    for ep in range(1, epochs + 1):
        model.train()
        t, tot, correct, loss_sum = time.time(), 0, 0, 0.0
        for xb, yb in batches(xtr, ytr, args.bs, True):
            xb = augment(normalize(xb), cfg["hflip"])
            out = model(xb)
            loss = crit(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            tot += len(yb)
        _, val_acc = evaluate(model, *data["val"])
        hist["train_loss"].append(loss_sum / tot)
        hist["train_acc"].append(correct / tot)
        hist["val_acc"].append(val_acc)
        flag = ""
        if val_acc >= best:
            best, flag = val_acc, "  *saved*"
            torch.save({"state_dict": model.state_dict(), "classes": cfg["classes"],
                        "labels": cfg["labels"], "healthy": cfg["healthy"],
                        "size": list(cfg["size"]), "crop": cfg.get("crop"), "arch": "resnet18",
                        "val_acc": val_acc, "epoch": ep}, MODELS_DIR / f"{args.task}_model.pt")
        print(f"epoch {ep:2d}/{epochs}  loss {loss_sum / tot:.4f}  train_acc {correct / tot:.4f}  "
              f"val_acc {val_acc:.4f}  ({time.time() - t:.0f}s){flag}", flush=True)

    # ---------------------------------------------------- final test eval --
    ckpt = torch.load(MODELS_DIR / f"{args.task}_model.pt")
    model.load_state_dict(ckpt["state_dict"])
    xte, yte = data["test"]
    probs, test_acc = evaluate(model, xte, yte)
    pred = probs.argmax(1).numpy()
    y = yte.numpy()
    names = [cfg["labels"][c] for c in cfg["classes"]]
    report = classification_report(y, pred, target_names=names, digits=4, output_dict=True)
    print(classification_report(y, pred, target_names=names, digits=4))
    healthy = cfg["classes"].index(cfg["healthy"])
    # binary view: "condition present" vs "healthy"
    yb, pb = (y != healthy), (pred != healthy)
    tp, tn = int((yb & pb).sum()), int((~yb & ~pb).sum())
    fp, fn = int((~yb & pb).sum()), int((yb & ~pb).sum())
    metrics = {
        "task": args.task, "model": "ResNet-18 (ImageNet pretrained, fine-tuned)",
        "epochs": epochs, "best_epoch": ckpt["epoch"], "best_val_acc": ckpt["val_acc"],
        "n_train": len(ytr), "n_val": len(data["val"][1]), "n_test": len(y),
        "test_accuracy": test_acc,
        "test_macro_f1": report["macro avg"]["f1-score"],
        "test_macro_auc_ovr": float(roc_auc_score(y, probs.numpy(), multi_class="ovr")),
        "binary_disease_vs_healthy": {
            "accuracy": (tp + tn) / len(y),
            "sensitivity": tp / max(1, tp + fn),
            "specificity": tn / max(1, tn + fp),
        },
        "per_class": {n: report[n] for n in names},
        "training_minutes": round((time.time() - t0) / 60, 1),
        "history": hist,
    }
    (RESULTS_DIR / f"{args.task}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"TEST accuracy {test_acc:.4f} | macro-F1 {metrics['test_macro_f1']:.4f} | "
          f"AUC {metrics['test_macro_auc_ovr']:.4f} | disease-vs-healthy {metrics['binary_disease_vs_healthy']}")

    # ---------------------------------------------------------- plots ------
    plot_confusion(confusion_matrix(y, pred), names,
                   f"{cfg['title']}\nTest confusion matrix - accuracy {test_acc:.2%}",
                   RESULTS_DIR / f"{args.task}_confusion_matrix.png")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    e = range(1, epochs + 1)
    ax[0].plot(e, hist["train_loss"], marker="o")
    ax[0].set_title("Training loss")
    ax[0].set_xlabel("epoch")
    ax[1].plot(e, hist["train_acc"], marker="o", label="train")
    ax[1].plot(e, hist["val_acc"], marker="o", label="validation")
    ax[1].set_title("Accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    fig.suptitle(cfg["title"])
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{args.task}_training_curves.png", dpi=130)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
