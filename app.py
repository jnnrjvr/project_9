import io
import json
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "tool_classifier.pth"
CONFIG_PATH = ARTIFACTS_DIR / "config.json"

LAB_USE_NOTES = {
    "Screwdriver": (
        "Ordinary laboratory use: Driving or loosening slotted or cross-recess screws "
        "on equipment enclosures, terminal blocks, and benchtop fixtures."
    ),
    "Pliers": (
        "Ordinary laboratory use: Gripping, bending, positioning, or cutting small wires, "
        "leads, and hardware components during assembly and maintenance."
    ),
    "Adjustable wrench": (
        "Ordinary laboratory use: Tightening or loosening hexagonal nuts, bolts, and "
        "threaded fittings of varying sizes on lab apparatus."
    ),
    "Hammer": (
        "Ordinary laboratory use: Applying controlled impact for light mechanical assembly, "
        "alignment, or tapping parts into place on a workbench."
    ),
}

TOOL_ICONS = {
    "Screwdriver": "🪛",
    "Pliers": "🗜️",
    "Adjustable wrench": "🔧",
    "Hammer": "🔨",
}


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at top right, #162238 0%, #0b1120 55%, #070b14 100%);
            color: #e2e8f0;
        }

        .hero-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.88), rgba(15, 23, 42, 0.94));
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
        }

        .hero-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }

        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 0.35rem 0;
        }

        .hero-subtitle {
            color: #94a3b8;
            font-size: 0.95rem;
            margin: 0;
            line-height: 1.5;
        }

        .result-card {
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.82));
            border: 1px solid rgba(52, 211, 153, 0.35);
            border-left: 5px solid #10b981;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-top: 0.5rem;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
        }

        .review-card {
            background: rgba(69, 26, 3, 0.45);
            border: 1px solid rgba(251, 191, 36, 0.4);
            border-left: 5px solid #f59e0b;
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-top: 0.5rem;
        }

        .note-box {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-top: 0.85rem;
            color: #cbd5e1;
            font-size: 0.92rem;
            line-height: 1.55;
        }

        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1rem;
            transition: all 0.2s ease;
        }

        div[data-testid="stFileUploader"] {
            background: rgba(15, 23, 42, 0.65);
            border: 1px dashed rgba(56, 189, 248, 0.4);
            border-radius: 14px;
            padding: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts():
    if not CONFIG_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Saved model artifacts not found. Run 'python train_model.py' first and commit the artifacts folder."
        )
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    classes = config["classes"]
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, config


def center_crop_square(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def prepare_tensor(img: Image.Image, config: dict) -> tuple[torch.Tensor, Image.Image]:
    cropped = center_crop_square(img)
    preprocess = transforms.Compose([
        transforms.Resize((config["image_size"], config["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=config["mean"], std=config["std"]),
    ])
    tensor = preprocess(cropped).unsqueeze(0)
    return tensor, cropped


def main():
    st.set_page_config(
        page_title="Lab Hand Tool Recognition • Group 09",
        page_icon="🔧",
        layout="wide",
    )
    inject_custom_css()

    if "history" not in st.session_state:
        st.session_state.history = []
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    with st.sidebar:
        st.markdown("### Project-9 • Group 09")
        st.caption("Applied Artificial Intelligence — Laboratory Hand Tool Classifier")
        st.divider()
        st.markdown("**Supported Classes**")
        for cls_name, icon in TOOL_ICONS.items():
            st.markdown(f"- {icon} **{cls_name}**")
        st.divider()
        st.markdown("**Input Guidelines**")
        st.caption(
            "• Upload one single hand tool on a desk or workshop surface.\n"
            "• Multi-tool kits, multiple primary tools, or other tool types should be sent to Manual Review."
        )

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Group 09 • Visual Inspection System</div>
            <div class="hero-title">AI-Based Laboratory Hand Tool Recognition</div>
            <p class="hero-subtitle">
                Upload a single laboratory hand tool photograph for automated visual classification,
                standard benchtop usage reference, and session logging.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model, config = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown("#### 1. Submit Tool Image")
        uploaded_file = st.file_uploader(
            "Drop a single hand tool image here (JPG, PNG, WEBP)",
            type=None,
            key=f"uploader_{st.session_state.uploader_key}",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            try:
                if len(raw_bytes) == 0:
                    raise UnidentifiedImageError("Empty file.")
                image = Image.open(io.BytesIO(raw_bytes))
                image.verify()
                image = Image.open(io.BytesIO(raw_bytes))
                image = ImageOps.exif_transpose(image).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError):
                st.error(
                    f"Unreadable or corrupt file: '{uploaded_file.name}'. "
                    "Please upload a valid tool image."
                )
                if st.button("🔄 Retry Upload", use_container_width=True):
                    st.session_state.uploader_key += 1
                    st.rerun()
                st.stop()

            st.image(image, caption=f"Preview: {uploaded_file.name}", use_container_width=True)
            st.caption("Status: Valid image loaded and ready for inference or Manual Review.")

    with right_col:
        st.markdown("#### 2. Recognition & Inspection")
        if uploaded_file is None:
            st.info("Upload an image on the left to preview the sample and run recognition.")
        else:
            btn1, btn2, btn3 = st.columns(3)
            run_clicked = btn1.button("🔍 Identify Tool", type="primary", use_container_width=True)
            review_clicked = btn2.button("📝 Manual Review", use_container_width=True)
            retry_clicked = btn3.button("🔄 Retry", use_container_width=True)

            if retry_clicked:
                st.session_state.uploader_key += 1
                st.rerun()

            if review_clicked:
                st.markdown(
                    """
                    <div class="review-card">
                        <strong>⚠️ Flagged for Manual Review</strong><br/>
                        <span style="color:#fde68a; font-size:0.92rem;">
                            User indicated an out-of-scope scene (multi-tool kit, multiple primary tools,
                            or unsupported tool category). No forced 4-class label was assigned.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.session_state.history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Input File": uploaded_file.name,
                    "Predicted Class": "Manual Review",
                    "Status": "Out-of-scope (User Review)",
                })

            if run_clicked:
                input_tensor, cropped_preview = prepare_tensor(image, config)
                with torch.no_grad():
                    logits = model(input_tensor)
                    probs = torch.softmax(logits, dim=1)[0]
                    pred_idx = int(torch.argmax(probs).item())
                    predicted_label = config["classes"][pred_idx]
                    confidence = float(probs[pred_idx].item())

                icon = TOOL_ICONS.get(predicted_label, "🛠️")
                use_note = LAB_USE_NOTES[predicted_label]

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div style="font-size:0.8rem; color:#6ee7b7; font-weight:600; text-transform:uppercase;">
                            Predicted Tool Category
                        </div>
                        <div style="font-size:1.65rem; font-weight:700; color:#ffffff; margin:0.2rem 0;">
                            {icon} {predicted_label}
                        </div>
                        <div style="font-size:0.9rem; color:#a7f3d0;">
                            Model Confidence: <strong>{confidence:.1%}</strong>
                        </div>
                        <div class="note-box">
                            {use_note}
                            <div style="margin-top:0.55rem; font-size:0.8rem; color:#94a3b8;">
                                <em>Educational lookup only — not an assessment of tool suitability for a specific task.</em>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander("View Model Input Crop & Class Probabilities"):
                    c1, c2 = st.columns([1, 1.4])
                    c1.image(cropped_preview, caption="224×224 Center Crop", width=180)
                    with c2:
                        for idx, cls_name in enumerate(config["classes"]):
                            p = float(probs[idx].item())
                            st.write(f"**{cls_name}** — {p:.1%}")
                            st.progress(min(max(p, 0.0), 1.0))

                st.session_state.history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Input File": uploaded_file.name,
                    "Predicted Class": predicted_label,
                    "Status": f"Recognized ({confidence:.1%})",
                })

    st.divider()
    h_left, h_right = st.columns([4, 1])
    h_left.markdown("#### 3. Current Session History")
    if h_right.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    if st.session_state.history:
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
    else:
        st.caption("No predictions recorded yet in this session.")


if __name__ == "__main__":
    main()