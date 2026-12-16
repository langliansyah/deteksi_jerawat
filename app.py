import base64
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import pipeline
from ultralytics import YOLO


MODEL_PATH = Path(__file__).parent / "weights" / "best.pt"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_UPLOAD_SIZE = 10 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE
model = None
human_classifier = None


def get_model() -> YOLO:
    global model
    if model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")
        model = YOLO(str(MODEL_PATH))
    return model


def get_human_classifier():
    global human_classifier
    if human_classifier is None:
        human_classifier = pipeline(
            "zero-shot-image-classification",
            model="openai/clip-vit-base-patch32",
        )
    return human_classifier


def check_human(image_bgr: np.ndarray) -> tuple[bool, dict[str, float]]:
    image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    labels = [
        "a human face or visible human skin",
        "a dog, cat, or other animal face, muzzle, or fur",
        "a cartoon, illustration, object, or scenery",
    ]
    results = get_human_classifier()(
        image,
        candidate_labels=labels,
        hypothesis_template="A photograph of {}.",
    )
    scores = {result["label"]: result["score"] for result in results}
    human_label = labels[0]
    is_human = (
        scores[human_label] >= 0.55
        and scores[human_label] > max(scores[labels[1]], scores[labels[2]])
    )
    return is_human, scores


def detect_acne(image_bgr: np.ndarray, confidence: float):
    prediction = get_model().predict(
        source=image_bgr,
        conf=confidence,
        verbose=False,
    )[0]
    height, width = image_bgr.shape[:2]
    boxes = []
    total_area = 0.0

    if prediction.boxes is not None and len(prediction.boxes) > 0:
        for box in prediction.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = [int(round(value)) for value in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width - 1, x2), min(height - 1, y2)
            box_width, box_height = max(0, x2 - x1), max(0, y2 - y1)
            if box_width > 0 and box_height > 0:
                boxes.append((x1, y1, box_width, box_height))
                total_area += float(box_width * box_height)

    area_ratio = (
        total_area / float(width * height) * 100.0
        if width * height > 0
        else 0.0
    )
    return boxes, area_ratio, prediction.plot(), prediction


def classify_severity(lesion_count: int, area_ratio: float):
    score = area_ratio + (lesion_count * 0.10)

    if area_ratio >= 9.0 or score >= 13.5:
        return (
            "Berat",
            score,
            "Area atau jumlah lesi terdeteksi cukup luas/banyak. Hindari memencet atau "
            "menggosok lesi secara mandiri agar tidak memperparah peradangan/bekas, dan "
            "disarankan berkonsultasi ke tenaga medis/dokter kulit. Perhatikan juga faktor "
            "pemicu seperti gesekan (mekanika) atau fluktuasi hormon.",
        )
    if area_ratio >= 3.0 or score >= 4.5:
        return (
            "Sedang",
            score,
            "Lesi tampak cukup terlihat di area kulit. Gunakan pembersih lembut, hindari "
            "menyentuh/memencet jerawat yang meradang, dan perhatikan faktor mekanika "
            "(seperti gesekan helm, masker, atau kain) maupun faktor hormonal.",
        )
    return (
        "Ringan",
        score,
        "Lesi terdeteksi relatif sedikit/kecil. Jaga kebersihan wajah secara lembut dengan "
        "produk non-comedogenic dan hindari memencet komedo/bintik agar tidak memicu iritasi baru.",
    )


def build_image_stages(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    scale = 800.0 / max(image_bgr.shape[:2])
    image = cv2.resize(
        image_bgr,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    ellipse = lambda size: cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (size, size),
    )

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, channel_a = lab[:, :, 0], lab[:, :, 1]

    skin = cv2.inRange(ycrcb, (20, 130, 75), (255, 185, 140))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, ellipse(15))
    skin = cv2.erode(skin, ellipse(15))

    has_skin = skin.any()
    dark_threshold = np.median(lightness[skin > 0]) * 0.45 if has_skin else 0
    dark_area = (lightness < dark_threshold).astype(np.uint8) * 255
    dark_area = cv2.morphologyEx(dark_area, cv2.MORPH_OPEN, ellipse(5))

    clean_skin = skin.copy()
    clean_skin[cv2.dilate(dark_area, ellipse(15)) > 0] = 0

    enhanced_lightness = cv2.createCLAHE(2.0, (8, 8)).apply(lightness)
    bump_score = cv2.morphologyEx(
        cv2.GaussianBlur(enhanced_lightness, (0, 0), 2),
        cv2.MORPH_TOPHAT,
        ellipse(25),
    ).astype(np.float32)

    blurred_a = cv2.GaussianBlur(channel_a.astype(np.float32), (0, 0), 2)
    skin_weight = (clean_skin > 0).astype(np.float32)
    background = cv2.GaussianBlur(blurred_a * skin_weight, (0, 0), 15) / (
        cv2.GaussianBlur(skin_weight, (0, 0), 15) + 1e-6
    )
    redness = np.maximum(blurred_a - background, 0)

    def z_score(values: np.ndarray) -> np.ndarray:
        selected = values[clean_skin > 0]
        if selected.size == 0:
            return np.zeros_like(values, dtype=np.float32)
        median = np.median(selected)
        mad = np.median(np.abs(selected - median)) * 1.4826
        return np.maximum(values - median, 0) / max(mad, 1.0)

    redness_score = z_score(redness) * skin_weight
    bump_score = z_score(bump_score) * skin_weight
    combined_score = np.maximum(redness_score, bump_score)

    threshold_mask = (combined_score > 2.0).astype(np.uint8) * 255
    opening_mask = cv2.morphologyEx(
        threshold_mask,
        cv2.MORPH_OPEN,
        ellipse(5),
    )
    display_score = lambda values: np.clip(values * 40, 0, 255).astype(np.uint8)

    return {
        "1. Resize": image.copy(),
        "2. YCrCb": ycrcb,
        "3. Mask Kulit": skin.copy(),
        "4. Area Gelap": dark_area,
        "5. Kulit Bersih": clean_skin.copy(),
        "6. Skor Merah": display_score(redness_score),
        "7. Skor Benjol": display_score(bump_score),
        "8. Threshold": threshold_mask,
        "9. Opening": opening_mask,
    }


def image_data_uri(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html",
        error="Ukuran foto maksimal 10 MB.",
        confidence="0.25",
    ), 413


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html", confidence="0.25")

    confidence = request.form.get("confidence", "0.25")
    try:
        confidence_value = float(confidence)
    except ValueError:
        return render_template(
            "index.html",
            error="Ambang confidence harus berupa angka.",
            confidence="0.25",
        ), 400

    if not 0.1 <= confidence_value <= 0.9:
        return render_template(
            "index.html",
            error="Ambang confidence harus antara 0,10 dan 0,90.",
            confidence="0.25",
        ), 400

    uploaded_file = request.files.get("image")
    if uploaded_file is None or not uploaded_file.filename:
        uploaded_file = request.files.get("camera_image")
    if uploaded_file is None or not uploaded_file.filename:
        return render_template(
            "index.html",
            error="Pilih foto terlebih dahulu.",
            confidence=confidence,
        ), 400

    extension = Path(uploaded_file.filename).suffix.lower().lstrip(".")
    if extension not in ALLOWED_EXTENSIONS:
        return render_template(
            "index.html",
            error="Format foto harus JPG, PNG, atau WEBP.",
            confidence=confidence,
        ), 400

    try:
        with Image.open(uploaded_file.stream) as source_image:
            original_image = ImageOps.exif_transpose(source_image).convert("RGB")
            original_image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return render_template(
            "index.html",
            error="File tidak dapat dibaca sebagai gambar. Coba pilih foto lain.",
            confidence=confidence,
        ), 400

    image_rgb = np.asarray(original_image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    is_human, clip_scores = check_human(image_bgr)
    common_result = {
        "confidence": confidence,
        "original_image": image_data_uri(original_image),
        "clip_scores": [
            {"label": label, "score": f"{score:.1%}"}
            for label, score in clip_scores.items()
        ],
    }

    if not is_human:
        return render_template(
            "index.html",
            **common_result,
            is_human=False,
            human_score=f"{clip_scores['a human face or visible human skin']:.1%}",
        )

    boxes, area_ratio, annotated_bgr, prediction = detect_acne(
        image_bgr,
        confidence_value,
    )
    severity, score, recommendation = classify_severity(len(boxes), area_ratio)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    annotated_image = Image.fromarray(annotated_rgb)
    image_stages = build_image_stages(image_bgr)
    stage_images = []
    for title, stage in image_stages.items():
        if stage.ndim == 2:
            stage_image = Image.fromarray(stage)
        elif "YCrCb" in title:
            stage_image = Image.fromarray(stage)
        else:
            stage_image = Image.fromarray(cv2.cvtColor(stage, cv2.COLOR_BGR2RGB))
        stage_images.append(
            {
                "title": title,
                "image": image_data_uri(stage_image),
            }
        )
    stage_images.append(
        {
            "title": "10. Hasil YOLO",
            "image": image_data_uri(annotated_image),
        }
    )
    return render_template(
        "index.html",
        **common_result,
        is_human=True,
        human_score=f"{clip_scores['a human face or visible human skin']:.1%}",
        result_image=image_data_uri(annotated_image),
        lesion_count=len(boxes),
        severity=severity,
        severity_score=f"{score:.2f}",
        area_ratio=f"{area_ratio:.2f}",
        recommendation=recommendation,
        stage_images=stage_images,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=False)
