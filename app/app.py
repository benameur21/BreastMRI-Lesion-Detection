"""
app.py
Application interactive Streamlit pour la detection de lesions mammaires (Groupe 02 - ACR5).
Charge un modele YOLO deja entraine (sans le reentrainer).

Lancement :
  streamlit run app/app.py
"""

import os
import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

st.set_page_config(page_title="Detection de lesions mammaires — ACR5", layout="centered")

st.title("Détection des lésions mammaires — Groupe 02 (ACR5)")
st.warning("⚠️ Prototype académique : ne remplace pas un diagnostic médical.")

DEFAULT_MODEL = "models/yolo_baseline_best.pt"
IMPROVED_MODEL = "models/yolo_improved_best.pt"

available_models = [p for p in [DEFAULT_MODEL, IMPROVED_MODEL] if os.path.exists(p)]

if not available_models:
    st.info(
        "Aucun modèle entraîné trouvé dans `models/`. "
        "Entraînez d'abord un modèle avec `python scripts/04_train_yolo.py --mode baseline`."
    )
    st.stop()

model_path = st.selectbox("Choisir un modèle entraîné :", available_models)
conf_threshold = st.slider("Seuil de confiance", min_value=0.05, max_value=0.95, value=0.25, step=0.05)


@st.cache_resource
def load_model(path):
    return YOLO(path)


uploaded_file = st.file_uploader("Charger une image IRM (.jpg / .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    model = load_model(model_path)

    results = model.predict(image, conf=conf_threshold, verbose=False)[0]

    # Dessiner les boites predites sur une copie de l'image
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        score = float(box.conf[0])
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((max(0, x1), max(0, y1 - 12)), f"lesion {score:.2f}", fill="red")
        detections.append({
            "classe": "lesion",
            "confiance": round(score, 3),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
        })

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Image originale", use_container_width=True)
    with col2:
        st.image(annotated, caption="Prédiction (bounding boxes)", use_container_width=True)

    st.subheader("Résultats de détection")
    if detections:
        st.table(detections)
    else:
        st.write("Aucune lésion détectée au-dessus du seuil sélectionné.")
