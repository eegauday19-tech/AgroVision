import streamlit as st
import pandas as pd
from PIL import Image
from pathlib import Path
import torch
import torchvision.transforms as transforms
from torchvision import models

# ============================================================
# AGROVISION — AI-POWERED PRECISION CROP PROTECTION
# Dual-model prototype: YOLO detection + ResNet50 classification
# ============================================================

st.set_page_config(
    page_title="AgroVision",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
YOLO_PATH = APP_DIR / "best.pt"
RESNET_PATH = APP_DIR / "balanced_aug_experiment.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.markdown("""
<style>
.main { background-color: #f7faf8; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; }
.status-box {
    background: #dcfce7; color: #166534; padding: 12px 18px;
    border-radius: 10px; font-weight: 700; margin-top: 15px;
}
.info-box {
    background: #e0f2fe; padding: 15px; border-radius: 10px; color: #075985;
}
.result-box {
    background: white; border: 1px solid #dbe4df; border-radius: 12px;
    padding: 20px; box-shadow: 0px 3px 12px rgba(0,0,0,0.05);
}
.footer { text-align: center; color: #64748b; padding: 30px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading YOLO disease detector...")
def load_yolo(model_file):
    from ultralytics import YOLO
    return YOLO(model_file)


@st.cache_resource(show_spinner="Loading ResNet50 classifier...")
def load_resnet(checkpoint_file):
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    class_names = checkpoint["classes"]
    net = models.resnet50(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, len(class_names))
    net.load_state_dict(checkpoint["model_state_dict"])
    net.to(DEVICE)
    net.eval()
    recorded_val_accuracy = float(checkpoint.get("best_val_accuracy", 0.0))
    return net, class_names, recorded_val_accuracy


# Sidebar/status
with st.sidebar:
    st.markdown("## 🌱 AgroVision")
    st.divider()
    st.markdown("### Model availability")
    st.write("YOLO detector:", "✅ Found" if YOLO_PATH.exists() else "⚠️ Missing")
    st.write("ResNet50 classifier:", "✅ Found" if RESNET_PATH.exists() else "⚠️ Missing")
    st.caption("YOLO localizes possible disease regions. ResNet50 predicts a whole-image class.")
    st.divider()
    st.markdown("### Prototype limits")
    st.info("GPS coordinates and precision-spray actions are simulated. No drone or sprayer is controlled.")
    st.caption(f"Inference device: {DEVICE}")

# Header
st.markdown("# 🌱 AgroVision")
st.markdown("### AI-Powered Precision Crop Protection")
st.markdown(
    '<div class="status-box">🌱 AGROVISION DUAL-MODEL PROTOTYPE</div>',
    unsafe_allow_html=True,
)
st.write("")

st.markdown("## 🎯 How AgroVision Works")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("### 🔍 DETECT")
    st.write("YOLO locates candidate disease regions in the uploaded image.")
with c2:
    st.markdown("### 🧠 CLASSIFY")
    st.write("ResNet50 gives an image-level tomato-leaf class prediction.")
with c3:
    st.markdown("### 📍 PLAN")
    st.write("The prototype displays a demo target zone; GPS and spray action are not live.")

st.markdown("## 📷 Crop Image Analysis")
st.write("Upload a tomato leaf image. Results are prototype predictions and should not be treated as a confirmed diagnosis.")
uploaded_file = st.file_uploader("Upload tomato leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("👆 Upload a tomato leaf image above to run both available models.")
else:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        st.stop()

    st.markdown("## 🖼️ Input")
    st.image(image, caption="Uploaded tomato leaf image", use_container_width=True)

    yolo_detections = []
    yolo_annotated = None
    yolo_error = None
    resnet_result = None
    resnet_error = None

    # YOLO object detection
    if YOLO_PATH.exists():
        try:
            detector = load_yolo(str(YOLO_PATH))
            prediction = detector.predict(source=image, conf=0.25, verbose=False)[0]
            plotted_bgr = prediction.plot()
            yolo_annotated = Image.fromarray(plotted_bgr[:, :, ::-1].copy())

            if prediction.boxes is not None:
                for box in prediction.boxes:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    class_name = prediction.names[class_id]
                    xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                    yolo_detections.append({
                        "Disease / class": class_name,
                        "Confidence": confidence,
                        "Box (x1,y1,x2,y2)": str(xyxy),
                    })
        except Exception as exc:
            yolo_error = str(exc)
    else:
        st.warning("YOLO checkpoint not found. Put best.pt in the same folder as app.py.")

    # ResNet50 whole-image classification
    if RESNET_PATH.exists():
        try:
            classifier, class_names, val_accuracy = load_resnet(str(RESNET_PATH))
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
            tensor = preprocess(image).unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                logits = classifier(tensor)
                scores = torch.softmax(logits, dim=1)[0]
                k = min(3, len(class_names))
                top_scores, top_indices = torch.topk(scores, k=k)
            resnet_result = {
                "top_class": class_names[int(top_indices[0])],
                "top_score": float(top_scores[0]),
                "table": pd.DataFrame({
                    "Class": [str(class_names[int(i)]).replace("_", " ").title() for i in top_indices],
                    "Score (uncalibrated)": [f"{float(s) * 100:.1f}%" for s in top_scores],
                }),
                "val_accuracy": val_accuracy,
            }
        except Exception as exc:
            resnet_error = str(exc)
    else:
        st.warning("ResNet checkpoint missing. Put balanced_aug_experiment.pth beside app.py.")

    # Side-by-side model panels
    st.markdown("## 🤖 Dual-model results")
    left, right = st.columns(2)
    with left:
        st.markdown("### YOLO — Detection")
        if yolo_error:
            st.error(f"YOLO could not run: {yolo_error}")
        elif yolo_annotated is not None:
            st.image(yolo_annotated, caption="YOLO bounding-box output", use_container_width=True)
            if yolo_detections:
                df_yolo = pd.DataFrame(yolo_detections)
                df_yolo["Confidence"] = df_yolo["Confidence"].map(lambda x: f"{x*100:.1f}%")
                st.dataframe(df_yolo, use_container_width=True, hide_index=True)
                st.success(f"{len(yolo_detections)} detection(s) returned.")
            else:
                st.warning("YOLO returned no boxes at confidence threshold 0.25.")
        else:
            st.info("YOLO result unavailable.")

    with right:
        st.markdown("### ResNet50 — Classification")
        if resnet_error:
            st.error(f"ResNet50 could not run: {resnet_error}")
        elif resnet_result:
            st.metric(
                "Top predicted class",
                str(resnet_result["top_class"]).replace("_", " ").title(),
            )
            st.metric("Top score (uncalibrated)", f"{resnet_result['top_score']*100:.1f}%")
            st.dataframe(resnet_result["table"], use_container_width=True, hide_index=True)
            st.caption(
                f"Recorded validation accuracy: {resnet_result['val_accuracy']:.2f}% "
                "(dataset validation result; not field accuracy)."
            )
        else:
            st.info("ResNet result unavailable.")

    st.warning(
        "Model scores are not calibrated probabilities. PlantVillage/PlantDoc validation "
        "does not guarantee performance on real farm images. Confirm disease with a qualified "
        "agronomist before applying treatment."
    )

    # Workflow / demo target
    st.markdown("## 🚁 AgroVision Workflow")
    workflow = pd.DataFrame({
        "Step": ["1", "2", "3"],
        "Action": ["DETECT", "LOCATE", "ACT"],
        "Description": [
            "YOLO proposes disease regions; ResNet50 predicts an image-level class.",
            "A demo GPS target zone is displayed (not derived from image geolocation).",
            "Treatment activation below is a simulation only.",
        ],
    })
    st.dataframe(workflow, use_container_width=True, hide_index=True)

    st.markdown("## 📍 GPS Target Zone")
    st.info("Demo coordinates only. They are not the uploaded image's location or a live drone GPS reading.")
    latitude, longitude = 17.3850, 78.4867
    st.map(pd.DataFrame({"latitude": [latitude], "longitude": [longitude]}),
           latitude="latitude", longitude="longitude", zoom=12)
    g1, g2, g3 = st.columns(3)
    g1.metric("Target zone", "ZONE-01")
    g2.metric("Demo latitude", f"{latitude:.4f}")
    g3.metric("Demo longitude", f"{longitude:.4f}")

    st.markdown("## 🚁 Precision Spray Control")
    st.write("Demonstration only — this button does not connect to or control a physical drone.")
    if st.button("🚁 Run Precision Spray Simulation", use_container_width=True):
        st.success("Simulation completed for demo ZONE-01.")
        st.write("✓ Candidate region reviewed")
        st.write("✓ Demo target zone displayed")
        st.write("✓ Spray path/action simulated (no hardware command sent)")
        st.progress(100)

st.markdown("## 💼 Project Value")
v1, v2, v3 = st.columns(3)
with v1:
    st.markdown('<div class="result-box"><h3>🎯 Precision</h3><p>Prototype workflow aims to focus treatment on identified target zones.</p></div>', unsafe_allow_html=True)
with v2:
    st.markdown('<div class="result-box"><h3>📈 Scalability</h3><p>Software could later be connected to validated drone imagery, GPS and flight-control systems.</p></div>', unsafe_allow_html=True)
with v3:
    st.markdown('<div class="result-box"><h3>💰 Business Model</h3><p>Potential models include drone services, farm treatment contracts and technology licensing.</p></div>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
<b>Judge-ready explanation:</b><br>
“AgroVision demonstrates a dual-model software prototype: YOLO proposes localized disease detections,
ResNet50 provides whole-image classification, and the app shows a simulated target zone and treatment
workflow. Real GPS, flight control and spraying are not yet connected; those require hardware integration
and field validation.”
</div>
""", unsafe_allow_html=True)
st.divider()
st.markdown(
    '<div class="footer"><b>AGROVISION</b> · AI-Powered Precision Crop Protection<br><br>DETECT → CLASSIFY → LOCATE → SIMULATE</div>',
    unsafe_allow_html=True,
)
