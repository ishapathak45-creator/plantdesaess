# web.py
# ------------------------------------------------------------
# Plant Doctor — Rule-based Leaf Disease Detector
# Designed by Agastyaan
# ------------------------------------------------------------
import io
from datetime import datetime
import numpy as np
from PIL import Image
import cv2
import streamlit as st

# ---------------------------- UI THEME / STYLES ----------------------------
st.set_page_config(page_title="Plant Doctor — by Agastyaan", page_icon="🌿", layout="wide")

PRIMARY = "#1d9a6c"
ACCENT = "#0e7a56"

st.markdown(
    f"""
    <style>
    .title-ag {{
        font-weight: 800; letter-spacing:-0.5px;
        background: linear-gradient(90deg, {PRIMARY}, #6fe3b5);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }}
    .watermark {{
        position: fixed; bottom: 10px; right: 12px; opacity: 0.7; 
        font-size: 12px; color: #9CA3AF;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="watermark">Designed by Agastyaan</div>', unsafe_allow_html=True)

# ---------------------------- HELPERS ----------------------------
def cv_to_pil(img_cv):
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

def percent_mask(mask):
    return 100.0 * (np.count_nonzero(mask) / mask.size if mask.size else 0)

def make_markdown_download(filename: str, content: str, label: str):
    b = content.encode("utf-8")
    st.download_button(label=label, data=b, file_name=filename, mime="text/markdown")

# ---------------------------- IMAGE ANALYSIS ----------------------------
def analyze_leaf(img_pil: Image.Image):
    img_np = np.array(img_pil)
    img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    blur = cv2.GaussianBlur(img_cv, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, (25, 40, 25), (95, 255, 255))
    yellow_mask = cv2.inRange(hsv, (15, 60, 60), (35, 255, 255))
    red1 = cv2.inRange(hsv, (0, 40, 30), (15, 255, 200))
    red2 = cv2.inRange(hsv, (160, 40, 30), (180, 255, 200))
    brown_mask = cv2.bitwise_or(red1, red2)

    contours, _ = cv2.findContours(brown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    spot_count = len([c for c in contours if cv2.contourArea(c) > 20])

    green_pct = percent_mask(green_mask)
    yellow_pct = percent_mask(yellow_mask)
    brown_pct = percent_mask(brown_mask)

    diagnosis = "Healthy Leaf"
    if brown_pct > 5 and spot_count > 3:
        diagnosis = "Leaf Spot / Early Blight (suspected)"
    elif yellow_pct > 10:
        diagnosis = "Nutrient Deficiency / Chlorosis (suspected)"

    features = {
        "green_%": round(green_pct, 2),
        "yellow_%": round(yellow_pct, 2),
        "brown_%": round(brown_pct, 2),
        "spot_count": spot_count,
        "diagnosis": diagnosis,
        "confidence": 0.75,
    }

    overlay = img_cv.copy()
    cv2.drawContours(overlay, contours, -1, (255, 0, 255), 2)

    overlays = {
        "original": img_pil,
        "spots_marked": cv_to_pil(overlay),
    }

    return features, overlays

def care_tips(diagnosis: str):
    tips = {
        "Leaf Spot / Early Blight (suspected)": [
            "Remove spotted leaves; sanitize tools.",
            "Avoid overhead watering.",
            "Use copper-based fungicides early if needed."
        ],
        "Nutrient Deficiency / Chlorosis (suspected)": [
            "Test soil for nutrient deficiency.",
            "Apply balanced fertilizers.",
            "Ensure proper watering."
        ],
        "Healthy Leaf": [
            "Maintain regular care.",
            "Inspect weekly.",
            "Ensure sunlight and spacing."
        ]
    }
    return tips.get(diagnosis, ["General care: monitor plant regularly."])

# ---------------------------- SIDEBAR ----------------------------
with st.sidebar:
    st.markdown('<h2 class="title-ag">Plant Doctor</h2>', unsafe_allow_html=True)
    st.write("Upload a leaf photo and detect possible diseases.")

# ---------------------------- MAIN APP ----------------------------
st.markdown('<h1 class="title-ag">🌿 Plant Doctor — Leaf Analysis</h1>', unsafe_allow_html=True)

img_file = st.file_uploader("Upload a leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"])
image = Image.open(img_file).convert("RGB") if img_file else None

if image is not None:
    features, overlays = analyze_leaf(image)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(overlays["original"], caption="Original", use_container_width=True)
    with c2:
        st.image(overlays["spots_marked"], caption="Detected Spots", use_container_width=True)

    st.subheader("Results")
    st.metric("Diagnosis", features["diagnosis"])
    st.metric("Confidence", f"{int(features['confidence']*100)}%")
    st.metric("Spots", str(features["spot_count"]))

    st.subheader("Care Tips")
    for tip in care_tips(features["diagnosis"]):
        st.write("• " + tip)

    # Build tips string separately to avoid f-string errors
    tips_list = "\n".join(["- " + t for t in care_tips(features["diagnosis"])])

    report_md = f"""# Plant Doctor — Leaf Report

*Date:* {datetime.now().strftime('%Y-%m-%d %H:%M')}
*Diagnosis:* {features['diagnosis']}
*Confidence:* {int(features['confidence']*100)}%

## Measurements
- Green: {features['green_%']}%
- Yellow: {features['yellow_%']}%
- Brown/Dark: {features['brown_%']}%
- Spot Count: {features['spot_count']}

## Care Tips
{tips_list}

---
Generated by Plant Doctor (Designed by Agastyaan).
"""
    make_markdown_download(
        filename=f"plant_doctor_report_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
        content=report_md,
        label="⬇ Download Report (.md)"
    )

else:
    st.info("Upload a leaf image to begin.")