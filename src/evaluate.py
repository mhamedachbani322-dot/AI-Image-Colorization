# -*- coding: utf-8 -*-
"""Évaluation du CNN de colorisation sur le jeu de validation (aucun entraînement).

Étapes :
1. Charger le modèle sauvegardé (models/cnn_colorization.pth).
2. Charger les données de validation prétraitées (L_val, AB_val).
3. Prédire les canaux A/B avec le CNN en mode eval (torch.no_grad).
4. Reconstruire les images colorisées en LAB -> BGR -> RGB.
5. Comparer avec l'original couleur (redimensionné 128×128) et avec une
   baseline « niveaux de gris » (A = B = 128, soit AB normalisé = 0).
6. Calculer MSE/MAE sur AB et MSE/PSNR sur les images RGB.
7. Générer une figure de exemples et sauvegarder métriques + rapport dans outputs/.

Aucun poids n'est modifié et aucun entraînement n'est lancé.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # rendu sans fenêtre
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_dataset  # noqa: E402
from src.model import create_model  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "human_images"
MODEL_PATH = PROJECT_ROOT / "models" / "cnn_colorization.pth"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_PATH = OUTPUT_DIR / "evaluation_examples.png"
METRICS_PATH = OUTPUT_DIR / "evaluation_metrics.json"
REPORT_PATH = OUTPUT_DIR / "rapport_evaluation.md"

IMG_SIZE = 128
INFERENCE_BATCH = 16
NUM_EXAMPLES = 6
SEED = 42

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ----------------------------- Fonctions -----------------------------
def lab_to_rgb(l_norm: np.ndarray, ab_norm: np.ndarray) -> np.ndarray:
    """Convertit L normalisé [0,1] + AB normalisé [-1,1] (2,H,W) en RGB uint8 (H,W,3).

    Les valeurs AB sont bornées à [-1, 1] pour rester dans la plage LAB 8 bits.
    """
    l_u8 = np.clip(np.rint(l_norm * 255.0), 0, 255).astype(np.uint8)
    ab = np.clip(ab_norm, -1.0, 1.0)
    a_u8 = np.clip(np.rint(ab[0] * 128.0 + 128.0), 0, 255).astype(np.uint8)
    b_u8 = np.clip(np.rint(ab[1] * 128.0 + 128.0), 0, 255).astype(np.uint8)
    lab = np.stack([l_u8, a_u8, b_u8], axis=-1)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_resized_rgb(path: Path) -> np.ndarray:
    """Charge l'original couleur et le redimensionne en 128×128 (RGB uint8)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Image introuvable ou illisible : {path}")
    bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr_from_mse(mse_value: float) -> float:
    if mse_value <= 0.0:
        return float("inf")
    return float(10.0 * math.log10((255.0 ** 2) / mse_value))


def fmt(x: float, dec: int = 4) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


# ----------------------------- Évaluation -----------------------------
def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    dataset = load_dataset()
    l_val = dataset["L_val"]  # (150, 1, 128, 128), float32, [0, 1]
    ab_val = dataset["AB_val"]  # (150, 2, 128, 128), float32, [-1, 1]
    val_files = dataset["val_files"]
    n_val = l_val.shape[0]
    if n_val == 0:
        raise RuntimeError("Jeu de validation vide.")

    # 1) Chargement du modèle sauvegardé (architecture + poids)
    model = create_model()
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"Modèle chargé : {MODEL_PATH} ({n_val} images de validation)")

    # 2) Inférence par lots, sans gradient
    x_val = torch.from_numpy(l_val)
    preds = []
    with torch.no_grad():
        for start in range(0, n_val, INFERENCE_BATCH):
            batch = x_val[start:start + INFERENCE_BATCH]
            out = model(batch)
            preds.append(out.cpu().numpy())
    pred_ab = np.concatenate(preds, axis=0)

    if pred_ab.shape != (n_val, 2, IMG_SIZE, IMG_SIZE):
        raise RuntimeError(f"Forme de prédiction inattendue : {pred_ab.shape}")
    if not np.isfinite(pred_ab).all():
        raise RuntimeError("La prédiction contient des valeurs non finies.")

    raw_min, raw_max = float(pred_ab.min()), float(pred_ab.max())
    clipped_fraction = float(np.mean(np.abs(pred_ab) > 1.0))
    print(f"Prédiction AB : shape={pred_ab.shape}, min={raw_min:.4f}, max={raw_max:.4f}, "
          f"part|AB|>1={100 * clipped_fraction:.3f} %")

    # 3) Métriques par image sur les 150 images de validation
    records = []
    for i in range(n_val):
        name = val_files[i]
        l_n = l_val[i, 0]
        ab_true = ab_val[i]
        ab_pred = pred_ab[i]

        rgb_gt = load_resized_rgb(RAW_DIR / name)               # vérité terrain 128×128
        rgb_pred = lab_to_rgb(l_n, ab_pred)                     # colorisation par le CNN
        rgb_gray = lab_to_rgb(l_n, np.zeros_like(ab_true))      # baseline sans couleur (AB = 0)
        rgb_true_lab = lab_to_rgb(l_n, ab_true)                 # contrôle de conversion LAB -> RGB

        ab_mse = float(np.mean((ab_pred - ab_true) ** 2))
        ab_mae = float(np.mean(np.abs(ab_pred - ab_true)))
        ab_baseline_mse = float(np.mean(ab_true ** 2))          # prédire AB = 0
        rgb_mse = mse(rgb_pred, rgb_gt)
        gray_rgb_mse = mse(rgb_gray, rgb_gt)
        roundtrip_mse = mse(rgb_true_lab, rgb_gt)

        records.append({
            "file": name,
            "ab_mse": ab_mse,
            "ab_mae": ab_mae,
            "ab_baseline_mse": ab_baseline_mse,
            "rgb_mse": rgb_mse,
            "rgb_psnr_dB": psnr_from_mse(rgb_mse),
            "gray_rgb_mse": gray_rgb_mse,
            "gray_psnr_dB": psnr_from_mse(gray_rgb_mse),
            "lab_roundtrip_psnr_dB": psnr_from_mse(roundtrip_mse),
            "chroma_pred": float(np.sqrt(ab_pred[0] ** 2 + ab_pred[1] ** 2).mean()),
            "chroma_true": float(np.sqrt(ab_true[0] ** 2 + ab_true[1] ** 2).mean()),
            "pred_mean_A": float(ab_pred[0].mean()),
            "pred_mean_B": float(ab_pred[1].mean()),
            "true_mean_A": float(ab_true[0].mean()),
            "true_mean_B": float(ab_true[1].mean()),
        })

    # 4) Métriques globales
    ab_mse_global = float(np.mean((pred_ab - ab_val) ** 2))
    ab_mae_global = float(np.mean(np.abs(pred_ab - ab_val)))
    ab_baseline_mse_global = float(np.mean(ab_val ** 2))
    rgb_mse_global = float(np.mean([r["rgb_mse"] for r in records]))
    gray_mse_global = float(np.mean([r["gray_rgb_mse"] for r in records]))
    rgb_psnr_global = psnr_from_mse(rgb_mse_global)
    gray_psnr_global = psnr_from_mse(gray_mse_global)
    roundtrip_psnr = float(np.mean([r["lab_roundtrip_psnr_dB"] for r in records]))

    psnr_arr = np.array([r["rgb_psnr_dB"] for r in records], dtype=np.float64)
    gray_psnr_arr = np.array([r["gray_psnr_dB"] for r in records], dtype=np.float64)
    chroma_pred_mean = float(np.mean([r["chroma_pred"] for r in records]))
    chroma_true_mean = float(np.mean([r["chroma_true"] for r in records]))

    # Biais de teinte et corrélation spatiale (sur tous les pixels de validation)
    pred_mean_A, pred_mean_B = float(pred_ab[:, 0].mean()), float(pred_ab[:, 1].mean())
    true_mean_A, true_mean_B = float(ab_val[:, 0].mean()), float(ab_val[:, 1].mean())
    neg_frac_A = float(np.mean(pred_ab[:, 0] < 0.0))
    neg_frac_B = float(np.mean(pred_ab[:, 1] < 0.0))
    both_pos_frac = float(np.mean((pred_ab[:, 0] > 0.0) & (pred_ab[:, 1] > 0.0)))
    corr_A = float(np.corrcoef(pred_ab[:, 0].ravel(), ab_val[:, 0].ravel())[0, 1])
    corr_B = float(np.corrcoef(pred_ab[:, 1].ravel(), ab_val[:, 1].ravel())[0, 1])
    psnr_gain = rgb_psnr_global - gray_psnr_global
    n_psnr_below_gray = int(np.sum(psnr_arr < gray_psnr_arr))

    global_metrics = {
        "nb_images_validation": n_val,
        "ab_mse_normalise": ab_mse_global,
        "ab_mae_normalise": ab_mae_global,
        "ab_mse_equivalents_8bits": ab_mse_global * (128.0 ** 2),
        "ab_baseline_mse_sans_couleur": ab_baseline_mse_global,
        "ab_mse_variation_vs_baseline_pct": 100.0 * (ab_mse_global - ab_baseline_mse_global) / ab_baseline_mse_global,
        "rgb_mse_pred_vs_original": rgb_mse_global,
        "rgb_psnr_dB_pred_vs_original": rgb_psnr_global,
        "rgb_mse_baseline_sans_couleur": gray_mse_global,
        "rgb_psnr_dB_baseline_sans_couleur": gray_psnr_global,
        "gain_psnr_vs_baseline_gris_dB": psnr_gain,
        "nb_images_psnr_sous_baseline_gris": n_psnr_below_gray,
        "psnr_dB_par_image_min": float(psnr_arr.min()),
        "psnr_dB_par_image_mediane": float(np.median(psnr_arr)),
        "psnr_dB_par_image_moyenne": float(psnr_arr.mean()),
        "psnr_dB_par_image_max": float(psnr_arr.max()),
        "psnr_dB_baseline_gris_par_image_moyenne": float(gray_psnr_arr.mean()),
        "chroma_moyen_predit": chroma_pred_mean,
        "chroma_moyen_reel": chroma_true_mean,
        "ratio_chroma_predit_sur_reel": chroma_pred_mean / chroma_true_mean if chroma_true_mean > 0 else float("nan"),
        "prediction_moyenne_A": pred_mean_A,
        "prediction_moyenne_B": pred_mean_B,
        "verite_moyenne_A": true_mean_A,
        "verite_moyenne_B": true_mean_B,
        "part_predictions_A_negatives": neg_frac_A,
        "part_predictions_B_negatives": neg_frac_B,
        "part_pixels_A_et_B_positifs": both_pos_frac,
        "correlation_spatiale_A": corr_A,
        "correlation_spatiale_B": corr_B,
        "prediction_min": raw_min,
        "prediction_max": raw_max,
        "part_prediction_hors_intervalle_1": clipped_fraction,
        "psnr_moyen_controle_lab_vers_rgb_dB": roundtrip_psnr,
    }
    print("\n--- Métriques globales (validation) ---")
    print(f"AB MSE normalisé : {ab_mse_global:.6f} (baseline sans couleur : {ab_baseline_mse_global:.6f})")
    print(f"AB MAE normalisé : {ab_mae_global:.6f}")
    print(f"RGB PSNR prédiction : {rgb_psnr_global:.2f} dB (baseline grise : {gray_psnr_global:.2f} dB)")
    print(f"PSNR par image : min {psnr_arr.min():.2f} / médiane {np.median(psnr_arr):.2f} / max {psnr_arr.max():.2f} dB")
    print(f"Chroma moyen prédit : {chroma_pred_mean:.4f} vs réel : {chroma_true_mean:.4f} "
          f"(ratio {chroma_pred_mean / chroma_true_mean:.2f})")
    print(f"Contrôle LAB -> RGB sur la vérité terrain : PSNR moyen {roundtrip_psnr:.2f} dB")

    # 5) Sélection d'exemples variés (quantiles de chroma réelle)
    chroma_true_all = np.sqrt(ab_val[:, 0] ** 2 + ab_val[:, 1] ** 2).mean(axis=(1, 2))
    order = np.argsort(chroma_true_all)
    quantiles = [0.02, 0.2, 0.4, 0.6, 0.8, 0.98]
    example_indices = sorted({int(order[int(q * (n_val - 1))]) for q in quantiles})[:NUM_EXAMPLES]
    while len(example_indices) < NUM_EXAMPLES:
        for k in order:
            if int(k) not in example_indices:
                example_indices.append(int(k))
                break
        example_indices.sort()

    # 6) Figure : originale, niveaux de gris (L), cible réelle, colorisation CNN
    fig, axes = plt.subplots(len(example_indices), 4, figsize=(15, 21.5), dpi=100)
    if len(example_indices) == 1:
        axes = axes[None, :]
    examples_for_json = []
    for row, idx in enumerate(example_indices):
        name = val_files[idx]
        rec = records[idx]
        bgr_raw = cv2.imread(str(RAW_DIR / name), cv2.IMREAD_COLOR)
        rgb_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
        l_n = l_val[idx, 0]
        rgb_gt = load_resized_rgb(RAW_DIR / name)
        rgb_pred = lab_to_rgb(l_n, pred_ab[idx])

        ax = axes[row]
        ax[0].imshow(rgb_raw)
        ax[0].set_title(f"Originale — {name}\n(640×640)", fontsize=10)
        ax[1].imshow(l_n, cmap="gray", vmin=0, vmax=1)
        ax[1].set_title("Niveaux de gris / canal L\n(entrée CNN, 128×128)", fontsize=10)
        ax[2].imshow(rgb_gt)
        ax[2].set_title("Couleur réelle\n(cible 128×128)", fontsize=10)
        ax[3].imshow(rgb_pred)
        ax[3].set_title(
            f"Colorisée par le CNN\nPSNR = {rec['rgb_psnr_dB']:.2f} dB — AB MSE = {rec['ab_mse']:.4f}",
            fontsize=10,
        )
        for a in ax:
            a.axis("off")

        examples_for_json.append({
            "index_validation": int(idx),
            "file": name,
            "chroma_reel": rec["chroma_true"],
            "chroma_predit": rec["chroma_pred"],
            "ab_mse": rec["ab_mse"],
            "ab_mae": rec["ab_mae"],
            "rgb_psnr_dB": rec["rgb_psnr_dB"],
            "gray_psnr_dB": rec["gray_psnr_dB"],
        })

    fig.suptitle(
        "Évaluation du CNN de colorisation — 1 epoch, 150 images de validation\n"
        "Colonnes : image originale, entrée L en niveaux de gris, cible couleur réelle 128×128, prédiction du CNN",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, bbox_inches="tight")
    plt.close(fig)

    # 7) Sauvegarde JSON
    metrics_json = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "modele": "models/cnn_colorization.pth",
        "donnees": "data/processed/dataset_128_lab.npz (split validation)",
        "metriques_globales": global_metrics,
        "exemples_affiches": examples_for_json,
        "metriques_par_image": [
            {
                "file": r["file"],
                "ab_mse": r["ab_mse"],
                "ab_mae": r["ab_mae"],
                "rgb_psnr_dB": r["rgb_psnr_dB"],
                "gray_psnr_dB": r["gray_psnr_dB"],
                "chroma_pred": r["chroma_pred"],
                "chroma_true": r["chroma_true"],
            }
            for r in records
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # 8) Rapport Markdown
    g = global_metrics
    better_ab = g["ab_mse_normalise"] < g["ab_baseline_mse_sans_couleur"]
    ab_gap_pct = g["ab_mse_variation_vs_baseline_pct"]
    psnr_gain = g["gain_psnr_vs_baseline_gris_dB"]
    ratio_chroma = g["ratio_chroma_predit_sur_reel"]
    lines: list[str] = []
    add = lines.append
    add("# Rapport d'évaluation — CNN de colorisation (1 epoch)")
    add("")
    add(f"- **Date** : {datetime.now().strftime('%d/%m/%Y à %H:%M')}")
    add("- **Modèle évalué** : `models/cnn_colorization.pth` (poids chargés, aucun entraînement lancé)")
    add(f"- **Jeu de validation** : {n_val} images (128×128), issues du découpage 80/20 préparé")
    add("- **Mode d'inférence** : `model.eval()` + `torch.no_grad()` sur CPU")
    add(f"- **Sortie du modèle** : `(N, 2, 128, 128)` en valeurs normalisées ; plage observée : {fmt(raw_min, 4)} à {fmt(raw_max, 4)}")
    add("")
    add("## 1. Métriques globales (150 images de validation)")
    add("")
    add("| Métrique | Valeur |")
    add("|---|---|")
    add(f"| MSE sur AB normalisé (objectif d'entraînement) | **{fmt(g['ab_mse_normalise'], 6)}** |")
    add(f"| MAE sur AB normalisé | {fmt(g['ab_mae_normalise'], 6)} |")
    add(f"| MSE sur AB — baseline « sans couleur » (AB = 0) | {fmt(g['ab_baseline_mse_sans_couleur'], 6)} |")
    add(f"| MSE sur AB en équivalents 8 bits (× 128²) | {fmt(g['ab_mse_equivalents_8bits'], 2)} |")
    add(f"| MSE RGB prédiction vs original (0–255) | {fmt(g['rgb_mse_pred_vs_original'], 2)} |")
    add(f"| **PSNR RGB prédiction vs original** | **{fmt(g['rgb_psnr_dB_pred_vs_original'], 2)} dB** |")
    add(f"| PSNR RGB baseline « sans couleur » (image grise) | {fmt(g['rgb_psnr_dB_baseline_sans_couleur'], 2)} dB (écart : {fmt(psnr_gain, 2)} dB) |")
    add(f"| Images où le PSNR prédit est inférieur à celui du gris | {g['nb_images_psnr_sous_baseline_gris']} / {n_val} ({fmt(100.0 * g['nb_images_psnr_sous_baseline_gris'] / n_val, 1)} %) |")
    add(f"| PSNR par image : min / médiane / max | {fmt(g['psnr_dB_par_image_min'], 2)} / {fmt(g['psnr_dB_par_image_mediane'], 2)} / {fmt(g['psnr_dB_par_image_max'], 2)} dB |")
    add(f"| Chroma moyen prédit / réel (ratio) | {fmt(g['chroma_moyen_predit'], 4)} / {fmt(g['chroma_moyen_reel'], 4)} ({fmt(ratio_chroma, 2)}) |")
    add(f"| A moyen prédit / réel | {fmt(g['prediction_moyenne_A'], 4)} / {fmt(g['verite_moyenne_A'], 4)} |")
    add(f"| B moyen prédit / réel | {fmt(g['prediction_moyenne_B'], 4)} / {fmt(g['verite_moyenne_B'], 4)} |")
    add(f"| Pixels prédits avec A > 0 et B > 0 | {fmt(100.0 * g['part_pixels_A_et_B_positifs'], 1)} % |")
    add(f"| Corrélation spatiale prédiction / vérité (A, B) | {fmt(g['correlation_spatiale_A'], 3)} / {fmt(g['correlation_spatiale_B'], 3)} |")
    add(f"| Prédictions hors [−1, 1] avant bornage | {fmt(100 * g['part_prediction_hors_intervalle_1'], 3)} % |")
    add(f"| Contrôle conversion LAB → RGB sur la vérité terrain | PSNR moyen {fmt(g['psnr_moyen_controle_lab_vers_rgb_dB'], 2)} dB |")
    add("")
    add("## 2. Interprétation et limites")
    add("")
    add("**Comparaison au point de départ « sans couleur » :**")
    add("")
    if better_ab:
        ab_phrase = f"soit une amélioration de {fmt(-ab_gap_pct, 1)} % par rapport à la baseline."
    else:
        ab_phrase = (f"soit {fmt(ab_gap_pct, 1)} % de plus que la baseline : après 1 epoch, le modèle ne fait pas mieux "
                     "que « pas de couleur » sur la cible AB.")
    add(f"- Sur la cible AB, la MSE du modèle est de {fmt(g['ab_mse_normalise'], 6)} contre "
        f"{fmt(g['ab_baseline_mse_sans_couleur'], 6)} pour une prédiction neutre (A = B = 0), {ab_phrase}")
    if psnr_gain > 0.5:
        psnr_phrase = "Le gain est net."
    elif psnr_gain >= 0.0:
        psnr_phrase = "L'écart est très faible, donc négligeable à ce stade."
    else:
        psnr_phrase = "La prédiction fait moins bien que l'image simplement grise."
    add(f"- En PSNR RGB, la prédiction atteint {fmt(g['rgb_psnr_dB_pred_vs_original'], 2)} dB contre "
        f"{fmt(g['rgb_psnr_dB_baseline_sans_couleur'], 2)} dB pour l'image grise (écart : {fmt(psnr_gain, 2)} dB). {psnr_phrase} "
        f"Sur {n_val} images, {g['nb_images_psnr_sous_baseline_gris']} "
        f"({fmt(100.0 * g['nb_images_psnr_sous_baseline_gris'] / n_val, 1)} %) ont même un PSNR inférieur à celui de l'image grise.")
    if ratio_chroma < 0.5:
        chroma_phrase = "Les couleurs prédites sont beaucoup trop pâles."
    elif ratio_chroma > 1.25:
        chroma_phrase = ("Le modèle sur-sature globalement les images, mais avec des teintes mal localisées "
                         "(voir le biais de teinte ci-dessous).")
    else:
        chroma_phrase = "Le niveau global de saturation est proche du réel."
    add(f"- Chroma moyen prédit : {fmt(g['chroma_moyen_predit'], 4)} contre {fmt(g['chroma_moyen_reel'], 4)} réel "
        f"(ratio {fmt(ratio_chroma, 2)}). {chroma_phrase}")
    add(f"- Biais de teinte : A moyen prédit = {fmt(g['prediction_moyenne_A'], 4)} (réel {fmt(g['verite_moyenne_A'], 4)}) et "
        f"B moyen prédit = {fmt(g['prediction_moyenne_B'], 4)} (réel {fmt(g['verite_moyenne_B'], 4)}). "
        f"{fmt(100.0 * g['part_pixels_A_et_B_positifs'], 1)} % des pixels prédits vérifient A > 0 et B > 0 (gamme rose/chair/jaune) ; "
        f"la part de valeurs négatives est de {fmt(100.0 * g['part_predictions_A_negatives'], 3)} % pour A et "
        f"{fmt(100.0 * g['part_predictions_B_negatives'], 3)} % pour B. Le réseau ne produit donc pas encore de vert (A < 0) ni de bleu (B < 0).")
    add(f"- Corrélation spatiale avec la vérité terrain : r(A) = {fmt(g['correlation_spatiale_A'], 3)}, "
        f"r(B) = {fmt(g['correlation_spatiale_B'], 3)} : faible. Le réseau ne localise encore que très partiellement les teintes.")
    add("")
    add("**Constat visuel (figure ci-dessous) :** les colorisations ressemblent à un voile rosé/brun appliqué sur toute l'image, "
        "avec des bandes horizontales de couleur et des zones noires teintées ; les couleurs ne correspondent pas aux objets "
        "(arrière-plan, vêtements, peau).")
    add("")
    add("**Limites du modèle actuel :**")
    add("")
    add("- Un seul epoch d'entraînement, sur un jeu de 598 images d'entraînement seulement : c'est un test technique, pas un modèle entraîné.")
    add("- La MSE est une perte moyenne : prédire des couleurs moyennes/fades est moins pénalisé que se tromper de teinte. "
        "Le PSNR RGB peut donc rester proche de celui d'une image grise.")
    add("- Peu de capacité et de diversité de données : le modèle ne peut pas encore généraliser finement les teintes de peau, les vêtements, les arrière-plans.")
    add("- Aucune représentation multi-échelle, ni skip connections (les connexions directes encodeur → décodeur) : les détails fins et les couleurs locales sont limités.")
    add("- L'évaluation porte sur 150 images de validation, toutes en 128×128 ; les métriques ne disent rien de la qualité en pleine résolution.")
    add("- La conversion LAB → RGB borne les AB prédits à [−1, 1] pour l'affichage ; les métriques AB sont calculées sur les sorties brutes du modèle.")
    add("")
    add("**Pistes possibles pour la suite (non appliquées ici) :**")
    add("")
    add("- Augmenter le nombre d'epochs et surveiller la loss de validation.")
    add("- Ajouter des skip connections ou une architecture U-Net légère pour mieux conserver les contours.")
    add("- Utiliser une loss perceptuelle ou L1 en complément de la MSE.")
    add("")
    add("## 3. Exemples affichés")
    add("")
    add(f"Figure : `outputs/evaluation_examples.png` (6 images de validation choisies à différents quantiles de chroma réelle).")
    add("")
    add("| Image | Chroma réel | Chroma prédit | AB MSE | AB MAE | PSNR RGB prédit | PSNR gris |")
    add("|---|---|---|---|---|---|---|")
    for ex in examples_for_json:
        add(f"| `{ex['file']}` | {fmt(ex['chroma_reel'], 4)} | {fmt(ex['chroma_predit'], 4)} | "
            f"{fmt(ex['ab_mse'], 4)} | {fmt(ex['ab_mae'], 4)} | {fmt(ex['rgb_psnr_dB'], 2)} dB | {fmt(ex['gray_psnr_dB'], 2)} dB |")
    add("")
    add("## 4. Fichiers créés ou modifiés")
    add("")
    add("- **Créé** : `src/evaluate.py`.")
    add("- **Créé** : `outputs/evaluation_examples.png` (figure comparative).")
    add("- **Créé** : `outputs/evaluation_metrics.json` (métriques globales + par image).")
    add("- **Créé** : `outputs/rapport_evaluation.md` (ce rapport).")
    add("- **Modifié** : aucun fichier existant. Le modèle `models/cnn_colorization.pth` a uniquement été lu.")
    add("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("\nExemples affichés :")
    for ex in examples_for_json:
        print(f" - {ex['file']}: AB MSE={ex['ab_mse']:.4f} | PSNR={ex['rgb_psnr_dB']:.2f} dB "
              f"(gris {ex['gray_psnr_dB']:.2f} dB) | chroma prédit/réel={ex['chroma_predit']:.3f}/{ex['chroma_reel']:.3f}")
    print("\nFichiers écrits :")
    for path in (FIGURE_PATH, METRICS_PATH, REPORT_PATH):
        print(f" - {path} ({path.stat().st_size / 1024:.1f} Ko)")


if __name__ == "__main__":
    main()
