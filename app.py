"""
MediScan AI - web app.   Run:  streamlit run app.py
Upload a brain MRI or a 12-lead ECG image and get an AI screening result.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from mediscan_core import MODELS_DIR, RESULTS_DIR, ROOT, TASKS, load_trained, overlay_cam, predict

torch.set_num_threads(4)
st.set_page_config(page_title="MediScan AI", page_icon="🩺", layout="wide")

SCAN_TYPES = {
    "🧠 Brain MRI - tumor detection": "brain",
    "❤️ ECG - cardiac condition detection": "ecg",
}


@st.cache_resource
def get_model(task):
    return load_trained(task)


def metrics(task):
    f = RESULTS_DIR / f"{task}_metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


# ------------------------------------------------------------------ sidebar --
st.sidebar.title("🩺 MediScan AI")
st.sidebar.caption("Deep-learning screening for brain tumors (MRI) and heart conditions (ECG)")
choice = st.sidebar.radio("Scan type", list(SCAN_TYPES))
task = SCAN_TYPES[choice]
cfg = TASKS[task]
m = metrics(task)
if m:
    st.sidebar.metric("Test accuracy", f"{m['test_accuracy']:.1%}")
    b = m["binary_disease_vs_healthy"]
    c1, c2 = st.sidebar.columns(2)
    c1.metric("Sensitivity", f"{b['sensitivity']:.1%}")
    c2.metric("Specificity", f"{b['specificity']:.1%}")
    st.sidebar.caption(f"ResNet-18 · trained on {m['n_train']} images · tested on {m['n_test']} unseen images")
st.sidebar.warning("Academic project. Not a medical device - results must be confirmed by a qualified doctor.")

if not (MODELS_DIR / f"{task}_model.pt").exists():
    st.error(f"No trained model found. Run `python train.py {task}` first.")
    st.stop()

model, ckpt = get_model(task)

# --------------------------------------------------------------------- main --
st.title(cfg["title"])
tab_scan, tab_perf = st.tabs(["Scan a patient", "Model performance"])

def scan_tab():
    left, right = st.columns([1, 1])
    with left:
        up = st.file_uploader("Upload scan (JPG / PNG)", type=["jpg", "jpeg", "png", "bmp"])
        samples = sorted((ROOT / "samples" / task).glob("*"))
        if samples:
            pick = st.selectbox("...or try a sample scan from the test set",
                                ["-"] + [s.name for s in samples])
            if up is None and pick != "-":
                up = ROOT / "samples" / task / pick
        show_cam = st.toggle("Show Grad-CAM heat-map (where the AI looked)", value=True)

    if up is None:
        with right:
            st.info("Upload a scan to get a prediction." + (
                "\n\nExpected input: an axial brain MRI slice." if task == "brain" else
                "\n\nExpected input: a full 12-lead ECG printout image (standard 4x3 + rhythm strip layout)."))
        return

    img = Image.open(up).convert("RGB")
    with st.spinner("Analysing scan..."):
        res = predict(model, ckpt, img, with_cam=show_cam)

    top, conf = res["top"], res["confidence"]
    label = ckpt["labels"][top]
    sick = top != ckpt["healthy"]
    p_disease = 1 - res["probs"][ckpt["healthy"]]

    with left:
        st.image(img, caption="Uploaded scan", width="stretch")
    if not res["valid_input"]:
        with right:
            kind = "an axial brain MRI slice" if task == "brain" else "a 12-lead ECG printout"
            st.error(f"### 🚫 This doesn't look like {kind}\n"
                     f"The image is too different from the scans the model was trained on "
                     f"(similarity {res['similarity']:.2f}, required ≥ {ckpt['ood']['threshold']:.2f}), "
                     f"so no diagnosis is given. Check that the correct scan type is selected in the sidebar.")
        return
    with right:
        if sick:
            st.error(f"### ⚠️ Condition detected: **{label}**")
        else:
            st.success(f"### ✅ {label} - no condition detected")
        a, b = st.columns(2)
        a.metric("Model confidence", f"{conf:.1%}")
        b.metric("Probability of any abnormality", f"{p_disease:.1%}")
        if conf < 0.6:
            st.warning("Low confidence - the scan may be unclear or outside what the model was trained on.")
        df = pd.DataFrame({"Condition": [ckpt["labels"][c] for c in res["probs"]],
                           "Probability": list(res["probs"].values())}).set_index("Condition")
        st.bar_chart(df, horizontal=True)
        if show_cam:
            st.image(overlay_cam(img, res["cam"], tuple(ckpt["size"]), ckpt.get("crop")),
                     caption="Grad-CAM: red = regions that drove the prediction",
                     width="stretch")


with tab_scan:
    scan_tab()

with tab_perf:
    if not m:
        st.info("Run training to generate metrics.")
    else:
        k = st.columns(4)
        k[0].metric("Accuracy", f"{m['test_accuracy']:.2%}")
        k[1].metric("Macro F1", f"{m['test_macro_f1']:.3f}")
        k[2].metric("Macro ROC-AUC", f"{m['test_macro_auc_ovr']:.3f}")
        k[3].metric("Disease vs healthy acc.", f"{m['binary_disease_vs_healthy']['accuracy']:.2%}")
        c1, c2 = st.columns(2)
        c1.image(str(RESULTS_DIR / f"{task}_confusion_matrix.png"))
        c2.image(str(RESULTS_DIR / f"{task}_training_curves.png"))
        st.dataframe(pd.DataFrame(m["per_class"]).T.round(4))
        st.caption(f"Train / val / test images: {m['n_train']} / {m['n_val']} / {m['n_test']} · "
                   f"best epoch {m['best_epoch']} of {m['epochs']} · trained in {m['training_minutes']} min on CPU")
