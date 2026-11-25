# 🩺 MediScan AI

**Deep-learning screening of brain tumors (MRI) and cardiac conditions (ECG)**
Semester project — Essentials of AI

MediScan AI is a web application where a user uploads a medical scan and a trained
convolutional neural network predicts whether the patient has the condition:

| Module | Input | Predicts |
|---|---|---|
| 🧠 **Brain tumor detection** | Brain MRI slice (JPG/PNG) | Glioma · Meningioma · Pituitary tumor · **No tumor** |
| ❤️ **Cardiac condition detection** | 12-lead ECG printout image (JPG/PNG) | Myocardial infarction · Abnormal heartbeat · History of MI · **Normal** |

For every scan the app shows the diagnosis, the confidence, the probability of every
class, and a **Grad-CAM heat-map** that highlights which part of the image the network
based its decision on (explainable AI).

> ⚠️ Academic project — not a certified medical device. Predictions must be confirmed by a doctor.

---

## 1. Results (on held-out test images never seen in training)

| Model | Test images | Accuracy | Macro F1 | Macro ROC-AUC | Sensitivity* | Specificity* |
|---|---|---|---|---|---|---|
| 🧠 Brain tumor (MRI) | 1311 | **99.31 %** | 0.993 | 0.9996 | 99.89 % | 99.26 % |
| ❤️ Cardiac (ECG) | 140 | **98.57 %** | 0.985 | 0.9994 | 98.97 % | 100.00 % |

\* *Disease vs healthy*: sensitivity = share of sick patients flagged, specificity = share of healthy patients correctly cleared.

The **input-validity check** rejected all 17 wrong-type test images (ECG given to the MRI model and vice versa, noise, drawings, blank images), while wrongly rejecting only 2 of 1,311 real MRI test scans and 0 of 140 real ECG test scans.

Confusion matrices and training curves are in [`results/`](results/) and on the
**Model performance** tab of the app.

---

## 2. Datasets (public)

**Brain Tumor MRI Dataset** — M. Nickparvar, Kaggle (2021).
7,023 T1-weighted contrast-enhanced MRI images combining the Figshare, SARTAJ and Br35H
datasets. Official split: 5,712 training / 1,311 testing images, 4 classes.
<https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset>
(downloaded from its Hugging Face mirror `Cayanaaa/BrainTumorDatasets`, which keeps the
official train/test split and needs no Kaggle API key).

**ECG Images dataset of Cardiac Patients** — A. H. Khan, M. Hussain, M. K. Malik,
Mendeley Data V2 (2021), DOI [10.17632/gwbz3fsgp8.2](https://data.mendeley.com/datasets/gwbz3fsgp8/2).
928 12-lead ECG images from Pakistani cardiac care units, 4 classes:
Normal (284), Abnormal heartbeat (233), Myocardial infarction (239), History of MI (172).
Paper: *"ECG Images dataset of Cardiac and COVID-19 Patients"*, Data in Brief 34 (2021) 106762.
Split here: stratified 70 % train / 15 % validation / 15 % test (fixed seed 42).

---

## 3. Method

* **Model:** ResNet-18 pretrained on ImageNet (transfer learning); final layer replaced by
  Dropout(0.3) + Linear(512 → 4). The whole network is fine-tuned.
* **Pre-processing:**
  * MRI → resized to 224×224, ImageNet normalisation.
  * ECG → **cropped to the waveform grid only** (the printed header contains the patient
    ID, date and heart-rate text; leaving it in would let the network "cheat" by reading
    text), then resized to 304×512 to keep the landscape aspect ratio and fine waveform detail.
* **Augmentation:** small random rotation, scaling, shifting and brightness/contrast jitter.
  Horizontal flips for MRI only — flipping an ECG would reverse time and is not a valid ECG.
* **Training:** AdamW (lr 5e-4, weight decay 1e-4), One-Cycle learning-rate schedule,
  cross-entropy with label smoothing 0.1 and class-balanced weights, batch size 32.
  Brain: 6 epochs, ECG: 15 epochs. The checkpoint with the best validation accuracy is kept.
* **Evaluation:** accuracy, per-class precision/recall/F1, macro ROC-AUC, confusion matrix, and
  a clinical "disease vs healthy" view (sensitivity / specificity).
* **Explainability:** Grad-CAM on the last convolutional block (`layer4`).
* **Input-validity check:** each upload is described by a frozen ImageNet ResNet-18 and compared with a bank of
  training scans (cosine similarity to the 5 nearest). If it is too different (for example, an ECG uploaded in MRI mode,
  or a random photo), the app refuses to diagnose. Threshold calibrated on the validation set (`calibrate_ood.py`).
* Runs on a normal laptop CPU — no GPU needed.

### Architecture

```
 scan (JPG/PNG) ─► crop (ECG only) ─► resize ─► normalise ─► ResNet-18 ─► softmax (4 classes)
                                                               │
                                                               └─► Grad-CAM heat-map
```

---

## 4. Project structure

```
MediScan-AI/
├── app.py              Streamlit web app (upload scan → prediction + Grad-CAM)
├── predict.py          Command-line prediction
├── train.py            Training + evaluation (writes models/ and results/)
├── mediscan_core.py    Shared code: datasets, preprocessing, model, Grad-CAM
├── calibrate_ood.py    Calibrates the input-validity check
├── progress.py         Live training progress bar
├── download_data.py    Downloads both public datasets
├── models/             Trained weights (brain_model.pt, ecg_model.pt)
├── results/            Metrics (JSON), confusion matrices, training curves
├── samples/            Example test-set scans for a quick demo
├── logs/               Training logs
├── REPORT.md           Project report
└── requirements.txt
```

---

## 5. How to run

```bash
pip install -r requirements.txt

# run the app with the already-trained models (Windows: just double-click run_app.bat)
streamlit run app.py              # opens http://localhost:8501

# command-line prediction
python predict.py brain samples/brain/glioma_1.jpg
python predict.py ecg   samples/ecg/mi_1.jpg --cam heatmap.png
```

To reproduce training from scratch:

```bash
python download_data.py           # ~360 MB, saved to ./data (or $MEDISCAN_DATA)
python train.py ecg               # ~25 min on CPU
python train.py brain             # ~30 min on CPU
python calibrate_ood.py           # input-validity check, ~1 min
```

---

## 6. Limitations

* The ECG model is trained on one hospital's printout format (4×3 + rhythm strip layout);
  photos of ECGs or other machine layouts may be predicted less reliably.
* The ECG dataset is small (928 images), so its test set (140 images) gives a less precise estimate
  than the brain test set (1,311 images).
* The MRI model classifies single 2-D slices; it does not segment the tumor or use 3-D volumes.
* The input-validity check catches clearly wrong images but not every subtle case (for example, a different MRI sequence).
* Not clinically validated — for education and research only.
