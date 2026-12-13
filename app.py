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

SUPPORTED_CLASSES = ["Screwdriver", "Pliers", "Adjustable wrench", "Hammer"]

LAB_USE_NOTES = {
    "Screwdriver": (
        "Ordinary laboratory use: Driving or loosening slotted or cross-recess screws "
        "on equipment enclosures, terminal blocks, and benchtop fixtures."
    ),
    "Pliers": (
        "Ordinary laboratory use: Gripping, bending, holding, or cutting small wires, "
        "leads, and hardware components during bench assembly and maintenance."
    ),
    "Adjustable wrench": (
        "Ordinary laboratory use: Turning hexagonal nuts, bolts, and threaded fittings of "
        "varying sizes on laboratory hardware."
    ),
    "Hammer": (
        "Ordinary laboratory use: Applying controlled impact for light mechanical assembly, "
        "alignment, or seating parts on a workbench."
    ),
}

SHORT_SPECS = {
    "Screwdriver": "Fasteners & terminal blocks",
    "Pliers": "Gripping & bending leads/wires",
    "Adjustable wrench": "Hex nuts, bolts & fittings",
    "Hammer": "Controlled light impact & seating",
}


def apply_pink_dashboard_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: #3b1325;
        }

        .stApp {
            background: linear-gradient(135deg, #ffe0e9 0%, #ffc2d4 52%, #ff9ebb 100%);
        }

        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 100% !important;
        }

        header[data-testid="stHeader"] {
            background: transparent;
            height: 2rem;
        }

        .top-banner {
            background: #ffe0e9;
            border: 2px solid #e05780;
            border-radius: 14px;
            padding: 0.95rem 1.35rem;
            margin-bottom: 0.85rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            box-shadow: 0 4px 14px rgba(224, 87, 128, 0.14);
        }

        .banner-title {
            font-size: 1.4rem;
            font-weight: 800;
            color: #5c1634;
            margin: 0;
            line-height: 1.2;
        }

        .banner-sub {
            font-size: 0.86rem;
            color: #7a2348;
            margin: 0.2rem 0 0 0;
        }

        .banner-pills {
            display: flex;
            gap: 0.45rem;
            flex-wrap: wrap;
        }

        .meta-pill {
            background: #ffc2d4;
            border: 1px solid #ff7aa2;
            color: #5c1634;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.3rem 0.65rem;
            border-radius: 999px;
        }

        .class-card {
            background: rgba(255, 224, 233, 0.92);
            border: 1.5px solid #ff7aa2;
            border-top: 4px solid #e05780;
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.85rem;
        }

        .class-card-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: #5c1634;
            margin: 0;
        }

        .class-card-desc {
            font-size: 0.78rem;
            color: #7a2348;
            margin: 0.15rem 0 0 0;
        }

        div[data-testid="column"] > div {
            background: rgba(255, 224, 233, 0.94);
            border: 1.5px solid #ff7aa2;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 14px rgba(224, 87, 128, 0.12);
        }

        .section-tag {
            display: inline-block;
            background: #e05780;
            color: #ffffff;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }

        .section-heading {
            font-size: 1.05rem;
            font-weight: 700;
            color: #5c1634;
            margin: 0 0 0.65rem 0;
            border-bottom: 1px solid #ff9ebb;
            padding-bottom: 0.4rem;
        }

        .prediction-box {
            background: #ffc2d4;
            border: 2px solid #e05780;
            border-left: 7px solid #e05780;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.6rem 0;
        }

        .pred-title {
            font-size: 1.35rem;
            font-weight: 800;
            color: #4f102b;
            margin: 0.1rem 0 0.3rem 0;
        }

        .pred-note {
            font-size: 0.88rem;
            color: #3b1325;
            line-height: 1.45;
            margin-bottom: 0.35rem;
        }

        .pred-disclaimer {
            font-size: 0.75rem;
            color: #7a2348;
            font-style: italic;
        }

        .review-box {
            background: #ffe8cf;
            border: 1.5px solid #d97706;
            border-left: 7px solid #d97706;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.6rem 0;
            color: #5c2d0c;
            font-size: 0.88rem;
        }

        .spec-strip {
            background: #ffc2d4;
            border: 1px solid #ff9ebb;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            font-size: 0.8rem;
            color: #5c1634;
            margin-top: 0.55rem;
        }

        .stButton > button[kind="primary"] {
            background-color: #e05780;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            font-weight: 700;
            padding: 0.45rem 0.6rem;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #c7426a;
            color: #ffffff;
        }

        .stButton > button {
            background-color: #ffc2d4;
            color: #5c1634;
            border: 1.5px solid #ff7aa2;
            border-radius: 8px;
            font-weight: 700;
            padding: 0.45rem 0.6rem;
        }

        .stButton > button:hover {
            background-color: #ff9ebb;
            color: #3b1325;
        }

        section[data-testid="stFileUploaderDropzone"] {
            background-color: #ffc2d4;
            border: 2px dashed #e05780;
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_trained_model():
    if not CONFIG_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found in 'artifacts/'. Run 'python.exe train_model.py' first."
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
    """Identical single-object center crop used in training and inference (F2)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def prepare_model_input(img: Image.Image, config: dict) -> tuple[torch.Tensor, Image.Image]:
    cropped = center_crop_square(img)
    transform = transforms.Compose([
        transforms.Resize((config["image_size"], config["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=config["mean"], std=config["std"]),
    ])
    tensor = transform(cropped).unsqueeze(0)
    return tensor, cropped


# ---- Out-of-scope check: do not force a label onto other tools ----
MIN_CONFIDENCE = 0.50      # reject if the top class probability is below this
SIMILARITY_MARGIN = 0.05   # extra allowance for new backgrounds, lighting and cameras
VAL_PERCENTILE = 0.05      # about 5% of real validation tools may be rejected
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OUT_OF_SCOPE_MESSAGE = (
    "Not recognized as a screwdriver, pliers, adjustable wrench or hammer. "
    "Select Manual Review, or Retry with another photo."
)


def image_features(model, tensor):
    with torch.no_grad():
        pooled = model.features(tensor).mean(dim=(2, 3))
    return nn.functional.normalize(pooled, dim=1)


@st.cache_resource
def load_references(_model, _config):
    """Features of the training photos, and a similarity cut-off set on validation photos."""
    def folder_features(split):
        found = []
        for path in sorted(Path("dataset", split).rglob("*")):
            if path.suffix.lower() in IMAGE_TYPES:
                tensor, _ = prepare_model_input(Image.open(path), _config)
                found.append(image_features(_model, tensor))
        if not found:
            raise FileNotFoundError(f"No images found in dataset/{split}/")
        return torch.cat(found)

    train = folder_features("train")
    val_best = (folder_features("val") @ train.T).max(dim=1).values
    threshold = torch.quantile(val_best, VAL_PERCENTILE).item() - SIMILARITY_MARGIN
    print(f"Out-of-scope similarity threshold: {threshold:.3f}")
    return train, threshold


def is_supported_tool(model, config, tensor, confidence):
    train, threshold = load_references(model, config)
    similarity = (image_features(model, tensor) @ train.T).max().item()
    ok = confidence >= MIN_CONFIDENCE and similarity >= threshold
    print(f"{'ACCEPTED' if ok else 'REJECTED'} | confidence {confidence:.2f} (needs {MIN_CONFIDENCE:.2f})"
          f" | similarity {similarity:.2f} (needs {threshold:.2f})", flush=True)
    return ok


def main():
    st.set_page_config(
        page_title="Group 09 — Laboratory Hand Tool Recognition",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    apply_pink_dashboard_theme()

    if "history" not in st.session_state:
        st.session_state.history = []
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    st.markdown(
        """
        <div class="top-banner">
            <div>
                <div class="banner-title">AI-Based Laboratory Hand Tool Recognition</div>
                <div class="banner-sub">
                    Group 09 &bull; Single-Tool Image Classification &amp; Ordinary Benchtop Use Reference
                </div>
            </div>
            <div class="banner-pills">
                <span class="meta-pill">Model: MobileNetV2 (4-Class)</span>
                <span class="meta-pill">Input: 1 Tool / Frame</span>
                <span class="meta-pill">Functions: F1–F6</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4, gap="small")
    for col, cls_name in zip([c1, c2, c3, c4], SUPPORTED_CLASSES):
        col.markdown(
            f"""
            <div class="class-card">
                <div class="class-card-title">{cls_name}</div>
                <div class="class-card-desc">{SHORT_SPECS[cls_name]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        model, config = load_trained_model()
        load_references(model, config)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    left_col, mid_col, right_col = st.columns([1.0, 1.25, 1.05], gap="medium")

    with left_col:
        st.markdown(
            '<span class="section-tag">F1 &amp; F2</span>'
            '<div class="section-heading">Image Input &amp; Preview</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload single hand tool photograph",
            type=None,
            key=f"tool_uploader_{st.session_state.uploader_key}",
        )

        valid_image = None
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            try:
                if len(raw_bytes) == 0:
                    raise UnidentifiedImageError("Empty file.")
                probe = Image.open(io.BytesIO(raw_bytes))
                probe.verify()
                opened = Image.open(io.BytesIO(raw_bytes))
                valid_image = ImageOps.exif_transpose(opened).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError):
                st.error(
                    f"Invalid or unreadable image: '{uploaded_file.name}'. "
                    "Upload an uncorrupted tool photo."
                )
                if st.button("Retry Input", use_container_width=True):
                    st.session_state.uploader_key += 1
                    st.rerun()
                st.stop()

            st.image(valid_image, caption=f"Input: {uploaded_file.name}", use_container_width=True)
            w, h = valid_image.size
            st.markdown(
                f"""
                <div class="spec-strip">
                    <strong>Status:</strong> Valid image loaded ({w}&times;{h} px)<br/>
                    <strong>Prep Pipeline:</strong> Center-square crop &rarr; 224&times;224 RGB &rarr; ImageNet norm
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="spec-strip">
                    <strong>Accepted Input:</strong> One hand tool on a desk or workshop surface.<br/>
                    <strong>Excluded / Manual Review:</strong> Multi-tool kits, multiple primary tools, or unsupported tools.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with mid_col:
        st.markdown(
            '<span class="section-tag">F3 • F4 • F5</span>'
            '<div class="section-heading">Classification, Lab Note &amp; Recovery</div>',
            unsafe_allow_html=True,
        )

        b1, b2, b3 = st.columns(3, gap="small")
        run_pred = b1.button(
            "Identify Tool",
            type="primary",
            use_container_width=True,
            disabled=(valid_image is None),
        )
        manual_rev = b2.button(
            "Manual Review",
            use_container_width=True,
            disabled=(valid_image is None),
        )
        retry_btn = b3.button(
            "Retry",
            use_container_width=True,
            disabled=(uploaded_file is None),
        )

        if retry_btn:
            st.session_state.uploader_key += 1
            st.rerun()

        if valid_image is None:
            st.info("Submit an image on the left to enable inference, Manual Review, or Retry.")
        else:
            if manual_rev:
                st.markdown(
                    """
                    <div class="review-box">
                        <strong>Manual Review Selected (Out-of-Scope Scene)</strong><br/>
                        User flagged this image as a multi-tool kit, multiple primary tools,
                        or an unsupported tool outside the 4 required classes. No forced label assigned.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.session_state.history.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Input": uploaded_file.name,
                    "Class": "Manual Review",
                    "Status": "Out-of-scope",
                })

            if run_pred:
                tensor, cropped = prepare_model_input(valid_image, config)
                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1)[0]
                    pred_idx = int(torch.argmax(probs).item())
                    pred_class = config["classes"][pred_idx]
                    conf = float(probs[pred_idx].item())

                if not is_supported_tool(model, config, tensor, conf):
                    st.markdown(f'<div class="review-box">{OUT_OF_SCOPE_MESSAGE}</div>', unsafe_allow_html=True)
                    st.session_state.history.insert(0, {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Input": uploaded_file.name,
                        "Class": "None",
                        "Status": "Not recognized",
                    })
                else:
                    note = LAB_USE_NOTES.get(pred_class, "Standard laboratory hand tool.")
                    st.markdown(
                        f"""
                        <div class="prediction-box">
                            <div style="font-size:0.74rem; font-weight:700; color:#8a2450; text-transform:uppercase;">
                                Predicted Tool Category
                            </div>
                            <div class="pred-title">{pred_class} &mdash; {conf:.1%}</div>
                            <div class="pred-note">{note}</div>
                            <div class="pred-disclaimer">
                                Educational lookup only; not an assessment of tool suitability for a specific job.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    p_col1, p_col2 = st.columns([0.85, 1.35], gap="small")
                    with p_col1:
                        st.image(cropped, caption="224×224 Model Input", use_container_width=True)
                    with p_col2:
                        st.markdown("**Class Confidence Distribution**")
                        for i, cname in enumerate(config["classes"]):
                            p = float(probs[i].item())
                            st.caption(f"{cname}: {p:.1%}")
                            st.progress(min(max(p, 0.0), 1.0))

                    st.session_state.history.insert(0, {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Input": uploaded_file.name,
                        "Class": pred_class,
                        "Status": f"Predicted ({conf:.1%})",
                    })

    with right_col:
        st.markdown(
            '<span class="section-tag">F6</span>'
            '<div class="section-heading">Current Session History</div>',
            unsafe_allow_html=True,
        )

        h_top1, h_top2 = st.columns([1.4, 1], gap="small")
        h_top1.caption(f"Recorded items: {len(st.session_state.history)}")
        if h_top2.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()

        if st.session_state.history:
            st.dataframe(
                st.session_state.history,
                use_container_width=True,
                hide_index=True,
                height=230,
            )
        else:
            st.markdown(
                """
                <div class="spec-strip">
                    No predictions recorded in the current session yet. Process at least two
                    inputs to verify session logging and reset (T4).
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="spec-strip" style="margin-top:0.75rem;">
                <strong>System Boundaries (Section L):</strong><br/>
                &bull; Single-tool visual classification only (no multi-tool detection).<br/>
                &bull; No automatic inventory database or tool-condition diagnosis.<br/>
                &bull; Predictions use visual features only (never filename text).
            </div>
            """,
            unsafe_allow_html=True,
        )
        
if __name__ == "__main__":
    main()