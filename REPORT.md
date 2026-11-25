# MediScan AI — Project Report

**Course:** Essentials of AI — Semester Project
**Title:** MediScan AI: Deep-Learning Detection of Brain Tumors from MRI and Cardiac Conditions from ECG Images
**Student:** _<your name / roll number>_
**Date:** November 2026

---

## Abstract

MediScan AI is a decision-support web application that analyses two kinds of medical
scans. A user uploads a brain MRI slice or a 12-lead ECG image, and a convolutional neural
network predicts whether the patient has a condition and which one. Both models use transfer
learning with an ImageNet-pretrained ResNet-18, fine-tuned on public datasets: the Brain Tumor MRI
dataset (7,023 images, 4 classes) and the ECG Images dataset of Cardiac Patients (928 images,
4 classes). On held-out test sets the brain model reaches **99.31 % accuracy**
(macro ROC-AUC 0.9996) and the ECG model reaches **98.57 % accuracy** (macro ROC-AUC 0.9994).
Every prediction comes with a Grad-CAM heat-map, so the user can see which part of the scan
drove the decision.

---

## 1. Introduction and motivation

* **Brain tumors.** Gliomas, meningiomas and pituitary adenomas are the most common primary brain
  tumors. MRI is the standard imaging test, but reading scans takes time and depends on the
  radiologist's experience. An automatic first screen can help prioritise urgent cases.
* **Cardiac disease.** Cardiovascular disease is the leading cause of death worldwide. The 12-lead
  ECG is cheap and available everywhere, but in many hospitals it is still kept as a paper printout
  or an image. Classifying ECG *images* directly lets these records be screened without
  specialised signal-acquisition hardware.

**Objective:** build one application that (1) trains accurate classifiers for both problems on
public data, (2) lets a user upload a scan and get a prediction instantly, and (3) explains
each prediction visually.

---

## 2. Datasets

| | Brain Tumor MRI | ECG Images of Cardiac Patients |
|---|---|---|
| Source | Nickparvar, Kaggle 2021 (Figshare + SARTAJ + Br35H) | Khan et al., Mendeley Data 2021, DOI 10.17632/gwbz3fsgp8.2 |
| Images | 7,023 | 928 |
| Classes | glioma, meningioma, pituitary, no tumor | normal, abnormal heartbeat, myocardial infarction (MI), history of MI |
| Split used | official: 5,712 train (10 % held out for validation) / 1,311 test | stratified 70 / 15 / 15 → 648 / 140 / 140 |

All test images are used **only once**, for the final evaluation. Model selection (choosing the
best epoch) uses the validation set.

---

## 3. Methodology

### 3.1 Pre-processing
* **MRI:** convert to RGB, resize to 224 × 224, ImageNet mean/std normalisation.
* **ECG:** the scanned report has a printed header containing patient ID, date, heart rate and
  so on. Because this text may correlate with the label (for example, IDs given out in batches per
  ward), a network could learn to read the text instead of the waveform, which is a form of *data
  leakage*. We therefore **crop each image to the waveform grid only**, then resize it to 304 × 512,
  keeping the landscape aspect ratio so thin waveform details survive.

### 3.2 Data augmentation
Random rotation (±10° MRI, ±2° ECG), scaling (±7.5 %), translation (±5 %) and
brightness/contrast jitter. Horizontal flipping is used for MRI only: flipping an ECG reverses
the time axis and produces a physiologically impossible trace.

### 3.3 Model
ResNet-18 (11.7 M parameters) pretrained on ImageNet. The final fully-connected layer is
replaced by `Dropout(0.3) → Linear(512, 4)` and all layers are fine-tuned. Transfer learning
lets a deep network learn from relatively small medical datasets, because low-level filters
(edges, textures) carry over from natural images.

### 3.4 Training
| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 5 × 10⁻⁴, weight decay 10⁻⁴ |
| LR schedule | One-Cycle (15 % warm-up, cosine decay) |
| Loss | Cross-entropy, label smoothing 0.1, class-balanced weights |
| Batch size | 32 |
| Epochs | 6 (brain), 15 (ECG); best-validation checkpoint kept |
| Hardware | Laptop CPU (no GPU) — ~30 min (brain), ~25 min (ECG) |

### 3.5 Explainability — Grad-CAM
Grad-CAM (Selvaraju et al., 2017) weights the feature maps of the last convolutional block by
the gradient of the predicted class score. This gives a heat-map of the regions that most
increased the prediction. The app overlays it on the scan.

### 3.6 Application
A Streamlit web app (`app.py`) where the user:

1. chooses the scan type (Brain MRI or ECG),
2. uploads an image (or picks a sample from the test set),
3. gets a clear verdict (*Condition detected: … / No condition detected*), the confidence,
   the probability of each class, a low-confidence warning when the confidence is under 60 %,
   and the Grad-CAM heat-map,
4. is told when an upload does not look like the selected scan type (input-validity check), in which case no
   diagnosis is shown,
5. can open a *Model performance* tab with the test metrics, confusion matrix and training curves.

A command-line tool (`predict.py`) does the same for scripting.

---

## 4. Results

### 4.1 Brain tumor MRI (test set, 1,311 images)

| Class | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| Glioma tumor | 100.00 % | 99.33 % | 99.67 % | 300 |
| Meningioma tumor | 97.75 % | 99.35 % | 98.54 % | 306 |
| No tumor | 99.75 % | 99.26 % | 99.50 % | 405 |
| Pituitary tumor | 99.67 % | 99.33 % | 99.50 % | 300 |
| **Overall accuracy** | | | **99.31 %** | 1311 |
| Macro F1 / macro ROC-AUC | | | 0.9930 / 0.9996 | |

![Brain confusion matrix](results/brain_confusion_matrix.png)
![Brain training curves](results/brain_training_curves.png)

### 4.2 ECG (test set, 140 images)

| Class | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| Normal ECG | 97.73 % | 100.00 % | 98.85 % | 43 |
| Abnormal heartbeat (arrhythmia) | 100.00 % | 94.29 % | 97.06 % | 35 |
| Myocardial infarction (heart attack) | 100.00 % | 100.00 % | 100.00 % | 36 |
| History of myocardial infarction | 96.30 % | 100.00 % | 98.11 % | 26 |
| **Overall accuracy** | | | **98.57 %** | 140 |
| Macro F1 / macro ROC-AUC | | | 0.9851 / 0.9994 | |

![ECG confusion matrix](results/ecg_confusion_matrix.png)
![ECG training curves](results/ecg_training_curves.png)

### 4.3 Clinical view — disease vs healthy

| Model | Accuracy | Sensitivity (disease caught) | Specificity (healthy correctly cleared) |
|---|---|---|---|
| Brain (tumor vs no tumor) | 99.69 % | 99.89 % | 99.26 % |
| ECG (any condition vs normal) | 99.29 % | 98.97 % | 100.00 % |

### 4.4 Discussion
* **Brain MRI.** 99.31 % accuracy on the official 1,311-image test set: only 9 errors. Most of them involve meningioma (2 gliomas and 2 pituitary tumors predicted as meningioma, 3 no-tumor scans called meningioma). Meningiomas can look like other tumors on a single slice, which matches what the literature reports. For the clinical question "is there a tumor?", sensitivity is 99.89 %: only 1 tumor scan out of 906 was called healthy.
* **ECG.** 98.57 % accuracy (2 errors in 140): both were *abnormal heartbeat* images (one predicted normal, one history of MI). MI was recognised perfectly. Grad-CAM shows the network concentrating on the waveforms; in the MI example we inspected, the heat-map sits on the waveforms of the inferior leads (II, III, aVF) rather than on the grid or blank paper. This suggests the network uses the ECG morphology itself (a qualitative check on a few examples, not a formal evaluation). Because the 140-image test set is small, the 95 % confidence interval of the accuracy is roughly ±2 %.
* **Header cropping.** Removing the printed text header from ECG images makes the reported accuracy *trustworthy*: the model cannot be recognising patient IDs or dates.
* **Wrong inputs.** A classifier on its own will confidently label any image. In testing, a sine-wave drawing was labelled 'myocardial infarction 70 %'. The added input-validity check (frozen ImageNet features + nearest-neighbour similarity to training scans) rejected all 17 wrong-type test images, at the cost of rejecting 2 of 1,451 genuine test scans (0.14 %). A first attempt that used the fine-tuned model's own features failed for the brain model (out-of-domain images all mapped close to 'no tumor'). That is why a frozen, general-purpose network was chosen for this check.
* **Training cost.** Both models were trained on a laptop CPU (no GPU): ~25 min (ECG) and ~30 min (brain). Transfer learning made this possible: validation accuracy passed 90 % after the very first epoch for both tasks.

---

## 5. Limitations and future work
* **ECG input format.** The ECG model has only seen one printout layout (4 × 3 grid + rhythm
  strip from one machine type). Photographs, other layouts or other paper speeds may need more
  diverse training data, or digitising the image into signals first (for example, using the
  PTB-XL dataset).
* **Dataset size.** 928 ECG images is small; the 140-image test set gives a wide confidence interval.
* **2-D slices.** The MRI model sees single slices. Real diagnosis uses 3-D volumes and multiple
  sequences; tumor segmentation (for example, U-Net on BraTS) would be a natural extension.
* **Out-of-distribution inputs.** The input-validity check rejects clearly wrong images (tested on 17), but
  subtle cases, such as an MRI of a different sequence or body part, could still pass. A larger set of
  'negative' examples would make it stronger.
* **Clinical validation.** The models have not been validated prospectively and must not be used
  for real diagnosis.

---

## 6. Conclusion
MediScan AI shows that transfer learning with a compact CNN can reach high accuracy on two
different medical imaging tasks while training on an ordinary laptop CPU in under an hour.
Adding Grad-CAM explanations and a simple upload interface makes the system usable and
transparent, both of which matter for AI in healthcare.

---

## References
1. M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle, 2021. doi:10.34740/KAGGLE/DSV/2645886
2. A. H. Khan, M. Hussain, M. K. Malik, "ECG Images dataset of Cardiac and COVID-19 Patients,"
   *Data in Brief*, vol. 34, 106762, 2021. Mendeley Data doi:10.17632/gwbz3fsgp8.2
3. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
4. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
   Localization," *ICCV*, 2017.
5. L. N. Smith, N. Topin, "Super-Convergence: Very Fast Training of Neural Networks Using Large
   Learning Rates" (One-Cycle policy), 2018.
6. J. Cheng et al., "Enhanced Performance of Brain Tumor Classification via Tumor Region
   Augmentation and Partition," *PLoS ONE*, 2015 (Figshare dataset).
