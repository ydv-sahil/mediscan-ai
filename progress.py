"""Live training progress viewer:  python progress.py   (Ctrl+C to quit)"""
import os
import re
import time
from pathlib import Path

LOGS = Path(__file__).parent / "logs"
JOBS = [("ECG model  ", "train_ecg.log", 15), ("Brain model", "train_brain.log", 6)]
EST_SEC = {"train_ecg.log": 100, "train_brain.log": 240}   # approx seconds per epoch on CPU


def bar(frac, width=30):
    n = int(frac * width)
    return "█" * n + "░" * (width - n)


def read(job):
    p = LOGS / job
    if not p.exists():
        return None
    t = p.read_text(errors="ignore")
    eps = re.findall(r"epoch\s+(\d+)/(\d+).*?val_acc ([\d.]+)\s+\((\d+)s\)", t)
    test = re.search(r"TEST accuracy ([\d.]+)", t)
    return eps, test, "data ready" in t


while True:
    lines, remaining = [], 0
    for name, job, total in JOBS:
        r = read(job)
        sec = EST_SEC[job]
        if r is None:
            lines.append(f"{name} [{bar(0)}]   0/{total}  waiting...")
            remaining += total * sec + 60
            continue
        eps, test, ready = r
        done = len(eps)
        total = int(eps[-1][1]) if eps else total
        if eps:
            sec = sum(int(e[3]) for e in eps) / done
        if test:
            status = f"DONE  test accuracy {float(test.group(1)):.2%}"
        elif not ready:
            status = "loading images..."
            remaining += total * sec + 40
        else:
            best = max(float(e[2]) for e in eps) if eps else 0
            status = f"best val acc {best:.2%}" if eps else "epoch 1 running..."
            remaining += (total - done) * sec + 15
        lines.append(f"{name} [{bar(done / total)}] {done:2d}/{total}  {status}")
    os.system("cls" if os.name == "nt" else "clear")
    print("MediScan AI - live training progress\n")
    print("\n".join(lines))
    if remaining:
        print(f"\nEstimated time left: ~{int(remaining // 60)} min {int(remaining % 60)} s"
              f"   (finishes ~{time.strftime('%H:%M', time.localtime(time.time() + remaining))})")
    else:
        print("\nAll training finished!")
        break
    time.sleep(5)
