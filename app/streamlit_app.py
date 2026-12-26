# -*- coding: utf-8 -*-
"""Interface Streamlit de la plateforme AI Image Colorization Cloud Platform.

Fonctionnalités actuelles :
- téléchargement d'une image en noir et blanc (jpg/png) ;
- chargement du modèle CNN V2 fine-tuné (models/cnn_colorization_v2_finetuned.pth) ;
- affichage de l'image originale, de l'image en niveaux de gris et de l'image colorisée ;
- téléchargement du résultat (PNG).

Le pipeline de prétraitement respecte celui utilisé pendant l'entraînement :
1. lecture de l'image (BGR) ;
2. redimensionnement en 128×128 (INTER_AREA) ;
3. conversion BGR → LAB ;
4. extraction du canal L normalisé [0,1] ;
5. prédiction A/B par le CNN ;
6. reconstruction LAB → RGB avec les A/B prédites ;
7. redimensionnement éventuel du résultat au format original pour le téléchargement.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Fonctions réutilisées depuis src/
from src.evaluate import lab_to_rgb  # noqa: E402
from src.model import create_model  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "cnn_colorization_v2_finetuned.pth"

st.set_page_config(
    page_title="AI Image Colorization Cloud Platform",
    page_icon="🎨",
    layout="wide",
)


@st.cache_data
def load_model():
    """Charge le modèle V2 fine-tuné une seule fois et le met en mode évaluation."""
    model = create_model()
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
    """Redimensionne en 128×128, convertit BGR → LAB et normalise le canal L.

    Retourne l_norm : (128, 128) float32 dans [0, 1].
    """
    img = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)  # uint8 : L, A, B
    l_norm = lab[..., 0].astype(np.float32) / 255.0
    return l_norm


def predict_colorization(l_norm: np.ndarray) -> np.ndarray:
    """Envoie le canal L au modèle et retourne les 2 canaux A/B prédictés (2, 128, 128)."""
    model = load_model()
    x = torch.from_numpy(l_norm).reshape(1, 1, l_norm.shape[0], l_norm.shape[1])
    with torch.inference_mode():
        out = model(x)
    return out[0].detach().cpu().numpy()


def image_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    """Encode une image RGB (H,W,3) en PNG."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Impossible d'encoder l'image en PNG.")
    return buf.tobytes()


st.title("AI Image Colorization Cloud Platform")
st.caption(
    "Téléchargez une image en noir et blanc. Le modèle CNN V2 fine-tuné "
    "colorise l'image en reconstruisant les canaux A/B dans l'espace LAB."
)

uploaded_file = st.file_uploader(
    "Télécharger une image (jpg ou png)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        data = np.frombuffer(uploaded_file.getvalue(), np.uint8)
        img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img_bgr is None:
            st.error("Impossible de lire l'image téléchargée.")
        else:
            # Image originale en RGB pour l'affichage
            original_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # Prétraitement : L normalisé (128×128)
            l_norm = preprocess_image(img_bgr)

            # Prédiction A/B par le modèle V2 fine-tuné
            ab_pred = predict_colorization(l_norm)

            # Reconstruction LAB -> RGB avec L (du prétraitement) et A/B prédites
            colorized_rgb = lab_to_rgb(l_norm, ab_pred)

            # Image en niveaux de gris (128×128), issue du canal L
            gray_128 = np.clip(np.rint(l_norm * 255.0), 0, 255).astype(np.uint8)
            gray_rgb = np.stack([gray_128] * 3, axis=-1)

            # Affichage côte à côte : originale / niveaux de gris / colorisée
            col1, col2, col3 = st.columns(3)
            with col1:
                st.subheader("Image originale")
                st.image(original_rgb, width="stretch")
            with col2:
                st.subheader("Niveaux de gris")
                st.image(gray_rgb, width="stretch")
            with col3:
                st.subheader("Image colorisée par le CNN")
                st.image(colorized_rgb, width="stretch")

            # Téléchargement du résultat redimensionné à la résolution originale
            result_to_download = colorized_rgb
            if original_rgb.shape[:2] != colorized_rgb.shape[:2]:
                result_to_download = cv2.resize(
                    cv2.cvtColor(colorized_rgb, cv2.COLOR_RGB2BGR),
                    (original_rgb.shape[1], original_rgb.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
                result_to_download = cv2.cvtColor(result_to_download, cv2.COLOR_BGR2RGB)

            try:
                data_result = image_to_png_bytes(result_to_download)
                st.download_button(
                    "Télécharger le résultat colorisé (PNG)",
                    data=data_result,
                    file_name="colorisation.png",
                    mime="image/png",
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Impossible de générer le fichier PNG du résultat : {exc}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Une erreur est survenue pendant le traitement : {exc}")