"""
MediScan AI - calibrate the input-validity (out-of-distribution) check.

A classifier always answers with one of its classes, even for a photo of a cat.
To catch wrong inputs, every image is described by a frozen ImageNet ResNet-18
(general-purpose features) and compared with a bank of training scans: cosine
similarity to the 5 nearest. The threshold lets 99.5 % of the held-out validation
scans pass (minus a 3 % margin). Uploads below it are rejected as
"this does not look like a brain MRI / 12-lead ECG".

    python calibrate_ood.py            # both tasks
"""
import sys

import torch
import torch.nn.functional as F

from mediscan_core import (MODELS_DIR, build_cache, gate_features, list_samples,
                           normalize, similarity_to_training)

for task in sys.argv[1:] or ["brain", "ecg"]:
    splits = list_samples(task)
    xtr, _ = build_cache(task, "train", splits["train"])
    xva, _ = build_cache(task, "val", splits["val"])
    xte, _ = build_cache(task, "test", splits["test"])
    idx = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0))[:2000]
    ood = {"bank": F.normalize(gate_features(normalize(xtr[idx])), dim=1)}
    val_sim = similarity_to_training(ood, gate_features(normalize(xva)))
    ood["threshold"] = float(torch.quantile(val_sim, 0.005)) * 0.97
    test_sim = similarity_to_training(ood, gate_features(normalize(xte)))
    torch.save(ood, MODELS_DIR / f"{task}_ood.pt")
    print(f"{task}: bank={len(ood['bank'])}  threshold={ood['threshold']:.3f}  "
          f"real test scans wrongly rejected: {(test_sim < ood['threshold']).sum().item()}/{len(test_sim)}")
