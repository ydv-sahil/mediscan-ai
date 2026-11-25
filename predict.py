"""
MediScan AI - command-line prediction.

    python predict.py brain path/to/mri.jpg
    python predict.py ecg   path/to/ecg.jpg  [--cam heatmap.png]
"""
import argparse

from mediscan_core import TASKS, load_trained, overlay_cam, predict

ap = argparse.ArgumentParser()
ap.add_argument("task", choices=TASKS)
ap.add_argument("image")
ap.add_argument("--cam", help="save a Grad-CAM overlay to this file")
a = ap.parse_args()

model, ckpt = load_trained(a.task)
res = predict(model, ckpt, a.image, with_cam=bool(a.cam))
label = ckpt["labels"][res["top"]]
status = "HEALTHY" if res["top"] == ckpt["healthy"] else "CONDITION DETECTED"
print(f"\n{TASKS[a.task]['title']}\n{'-' * 40}\nResult: {status} -> {label} ({res['confidence']:.1%})\n")
for c, p in sorted(res["probs"].items(), key=lambda kv: -kv[1]):
    print(f"  {ckpt['labels'][c]:40s} {p:6.1%}  {'#' * int(p * 30)}")
if a.cam:
    overlay_cam(a.image, res["cam"], tuple(ckpt["size"]), ckpt.get("crop")).save(a.cam)
    print(f"\nGrad-CAM saved to {a.cam}")
