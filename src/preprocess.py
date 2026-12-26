# -*- coding: utf-8 -*-
"""Prétraitement du dataset d'images humaines pour la colorisation (LAB, 128x128).

Étapes réalisées :
1. Lecture des images originales avec OpenCV (en lecture seule).
2. Détection des images strictement en niveaux de gris (exclues du jeu supervisé).
3. Redimensionnement en 128x128 (interpolation INTER_AREA) puis conversion BGR -> LAB.
4. Normalisation :
      - canal L (entrée CNN)        : L_uint8 / 255.0            -> [0, 1]
      - canaux A, B (cibles CNN)    : (AB_uint8 - 128.0) / 128.0 -> [-1, 1]
5. Séparation aléatoire entraînement / validation 80/20 (graine fixe = 42)
   sur les images couleur valides.
6. Sauvegarde dans data/processed/ (tableaux float32 au format NCHW + métadonnées).
7. Vérifications numériques et génération d'une figure d'exemples dans outputs/.

Les images de data/raw/human_images/ ne sont jamais modifiées.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # rendu sans fenêtre (script)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ----------------------------- Configuration -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "human_images"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMG_SIZE = 128
VAL_RATIO = 0.2
SEED = 42

NPZ_PATH = PROCESSED_DIR / "dataset_128_lab.npz"
METADATA_PATH = PROCESSED_DIR / "metadata_pretraitement.json"
FIGURE_PATH = OUTPUT_DIR / "exemples_pretraitement.png"
REPORT_PATH = OUTPUT_DIR / "rapport_pretraitement.md"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ----------------------------- Fonctions utiles -----------------------------
def file_number(path: Path) -> int:
    """Numéro d'ordre du fichier (img-12.jpg -> 12)."""
    return int(path.stem.split("-")[1])


def is_strictly_grayscale(bgr: np.ndarray) -> bool:
    """Vrai si tous les pixels vérifient B = G = R."""
    return bool(
        np.array_equal(bgr[..., 0], bgr[..., 1])
        and np.array_equal(bgr[..., 1], bgr[..., 2])
    )


def read_bgr(path: Path) -> np.ndarray:
    """Lit une image en couleur avec OpenCV ; lève une erreur si illisible."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Impossible de lire l'image : {path}")
    return bgr


def process_sample(path: Path):
    """Retourne (bgr_128, gris_128, lab_uint8, L_normalise, AB_normalise)."""
    bgr = read_bgr(path)
    bgr = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)  # uint8 : L, a, b dans [0, 255]

    l_uint8 = lab[..., 0]
    ab_uint8 = lab[..., 1:3]

    l_norm = l_uint8.astype(np.float32) / 255.0
    ab_norm = (ab_uint8.astype(np.float32) - 128.0) / 128.0
    return bgr, gray, lab, l_norm, ab_norm


def new_checks() -> dict:
    """Compteurs pour les vérifications numériques."""
    return {
        "max_denorm_error": 0.0,
        "bgr_abs_sum": 0.0,
        "bgr_sq_sum": 0.0,
        "bgr_max": 0,
        "bgr_count": 0,
        "gray_n": 0,
        "gray_sx": 0.0,
        "gray_sy": 0.0,
        "gray_sxx": 0.0,
        "gray_syy": 0.0,
        "gray_sxy": 0.0,
        "gray_abs_diff_sum": 0.0,
    }


def fill_split(paths: list[Path], checks: dict):
    """Remplit les tableaux L (N,1,H,W) et AB (N,2,H,W) normalisés.

    Effectue aussi les contrôles de dénormalisation, de reconstruction LAB -> BGR
    et de cohérence entre canal L et niveaux de gris.
    """
    n = len(paths)
    L_arr = np.empty((n, 1, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    AB_arr = np.empty((n, 2, IMG_SIZE, IMG_SIZE), dtype=np.float32)

    for i, path in enumerate(paths):
        bgr, gray, lab, l_norm, ab_norm = process_sample(path)

        L_arr[i, 0] = l_norm
        AB_arr[i] = ab_norm.transpose(2, 0, 1)  # (H,W,2) -> (2,H,W)

        # 1) La dénormalisation retrouve-t-elle les valeurs LAB 8 bits ?
        l_back = l_norm * 255.0
        ab_back = ab_norm * 128.0 + 128.0
        err = max(
            float(np.abs(l_back - lab[..., 0]).max()),
            float(np.abs(ab_back - lab[..., 1:3]).max()),
        )
        checks["max_denorm_error"] = max(checks["max_denorm_error"], err)

        # 2) Reconstruction LAB -> BGR pour contrôler la conversion aller-retour
        lab_rec = np.empty_like(lab)
        lab_rec[..., 0] = np.clip(np.rint(l_back), 0, 255).astype(np.uint8)
        lab_rec[..., 1:3] = np.clip(np.rint(ab_back), 0, 255).astype(np.uint8)
        bgr_rec = cv2.cvtColor(lab_rec, cv2.COLOR_LAB2BGR)
        diff = np.abs(bgr_rec.astype(np.int16) - bgr.astype(np.int16))
        checks["bgr_abs_sum"] += float(diff.sum())
        checks["bgr_sq_sum"] += float((diff.astype(np.float64) ** 2).sum())
        checks["bgr_max"] = max(checks["bgr_max"], int(diff.max()))
        checks["bgr_count"] += int(diff.size)

        # 3) Comparaison canal L / niveaux de gris classiques
        x = lab[..., 0].astype(np.float64).ravel()
        y = gray.astype(np.float64).ravel()
        checks["gray_n"] += x.size
        checks["gray_sx"] += float(x.sum())
        checks["gray_sy"] += float(y.sum())
        checks["gray_sxx"] += float((x * x).sum())
        checks["gray_syy"] += float((y * y).sum())
        checks["gray_sxy"] += float((x * y).sum())
        checks["gray_abs_diff_sum"] += float(np.abs(x - y).sum())

    return L_arr, AB_arr


def array_stats(a: np.ndarray) -> dict:
    return {
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "std": float(a.std()),
    }


def fmt(x: float, dec: int = 3) -> str:
    """Formate un nombre à la française (virgule décimale)."""
    return f"{x:.{dec}f}".replace(".", ",")


# ----------------------------- Figure d'exemples -----------------------------
def build_examples_figure() -> list[dict]:
    """Construit outputs/exemples_pretraitement.png à partir du jeu sauvegardé."""
    with np.load(NPZ_PATH, allow_pickle=False) as data:
        L_train = data["L_train"]
        AB_train = data["AB_train"]
        L_val = data["L_val"]
        AB_val = data["AB_val"]
        train_files = [str(x) for x in data["train_files"]]
        val_files = [str(x) for x in data["val_files"]]

    def mean_chroma(ab: np.ndarray) -> np.ndarray:
        return np.sqrt(ab[:, 0] ** 2 + ab[:, 1] ** 2).mean(axis=(1, 2))

    train_scores = mean_chroma(AB_train)
    val_scores = mean_chroma(AB_val)

    i_train_colorful = int(np.argmax(train_scores))
    i_train_median = int(np.argsort(train_scores)[len(train_scores) // 2])
    i_val_colorful = int(np.argmax(val_scores))

    examples = [
        ("TRAIN", train_files[i_train_colorful], L_train[i_train_colorful], AB_train[i_train_colorful]),
        ("TRAIN", train_files[i_train_median], L_train[i_train_median], AB_train[i_train_median]),
        ("VAL", val_files[i_val_colorful], L_val[i_val_colorful], AB_val[i_val_colorful]),
    ]

    cmap_a = LinearSegmentedColormap.from_list("a_map", ["#1a9850", "#f7f7f7", "#d7191c"])
    cmap_b = LinearSegmentedColormap.from_list("b_map", ["#2c7bb6", "#f7f7f7", "#f4c20d"])

    fig, axes = plt.subplots(len(examples), 6, figsize=(21.5, 11.5), dpi=110)
    infos = []

    for row, (split, name, l_norm, ab_norm) in enumerate(examples):
        ax = axes[row]
        l_norm = l_norm[0]
        a_norm, b_norm = ab_norm[0], ab_norm[1]

        bgr_raw = read_bgr(RAW_DIR / name)
        rgb_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
        bgr_128 = cv2.resize(bgr_raw, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        gray_128 = cv2.cvtColor(bgr_128, cv2.COLOR_BGR2GRAY)

        # Reconstruction LAB -> BGR -> RGB à partir des seules valeurs normalisées
        lab_rec = np.empty((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        lab_rec[..., 0] = np.clip(np.rint(l_norm * 255.0), 0, 255).astype(np.uint8)
        lab_rec[..., 1] = np.clip(np.rint(a_norm * 128.0 + 128.0), 0, 255).astype(np.uint8)
        lab_rec[..., 2] = np.clip(np.rint(b_norm * 128.0 + 128.0), 0, 255).astype(np.uint8)
        rgb_rec = cv2.cvtColor(cv2.cvtColor(lab_rec, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)

        # Indicateurs par exemple
        corr_l_gray = float(np.corrcoef(l_norm.ravel(), gray_128.astype(np.float32).ravel())[0, 1])
        mae_l_gray = float(np.abs(l_norm * 255.0 - gray_128.astype(np.float32)).mean())
        rgb_128 = cv2.cvtColor(bgr_128, cv2.COLOR_BGR2RGB)
        mse = float(np.mean((rgb_rec.astype(np.float64) - rgb_128.astype(np.float64)) ** 2))
        psnr = 10.0 * math.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")
        infos.append({
            "split": split, "file": name, "chroma_moyen": float(np.sqrt(a_norm ** 2 + b_norm ** 2).mean()),
            "corr_L_gray": corr_l_gray, "mae_L_gray_8bit": mae_l_gray, "psnr_reconstruction_dB": psnr,
        })

        ax[0].imshow(rgb_raw)
        ax[0].set_title(f"{split} — {name}\nOriginale (640×640)", fontsize=10)
        ax[1].imshow(gray_128, cmap="gray", vmin=0, vmax=255)
        ax[1].set_title("Niveaux de gris\n(128×128, 0–255)", fontsize=10)
        ax[2].imshow(l_norm, cmap="gray", vmin=0, vmax=1)
        ax[2].set_title("Canal L — entrée CNN\nnormalisé [0, 1]", fontsize=10)
        im_a = ax[3].imshow(a_norm, cmap=cmap_a, vmin=-1, vmax=1)
        ax[3].set_title("Canal A — cible\n[-1, 1] (vert → rouge)", fontsize=10)
        im_b = ax[4].imshow(b_norm, cmap=cmap_b, vmin=-1, vmax=1)
        ax[4].set_title("Canal B — cible\n[-1, 1] (bleu → jaune)", fontsize=10)
        ax[5].imshow(rgb_rec)
        ax[5].set_title("Reconstruction LAB → RVB\n(contrôle visuel)", fontsize=10)

        for a in ax:
            a.axis("off")
        cb_a = fig.colorbar(im_a, ax=ax[3], orientation="horizontal", fraction=0.05, pad=0.02)
        cb_a.set_ticks([-1, 0, 1])
        cb_a.ax.tick_params(labelsize=7)
        cb_b = fig.colorbar(im_b, ax=ax[4], orientation="horizontal", fraction=0.05, pad=0.02)
        cb_b.set_ticks([-1, 0, 1])
        cb_b.ax.tick_params(labelsize=7)

    fig.suptitle(
        "Prétraitement LAB (128×128) — original, niveaux de gris, canal L, cibles A et B, reconstruction\n"
        "Couleurs : A vert (négatif) → blanc (0) → rouge (positif) ; B bleu (négatif) → blanc (0) → jaune (positif)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, bbox_inches="tight")
    plt.close(fig)
    return infos


# ----------------------------- Programme principal -----------------------------
def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1. Inventaire des images originales ---
    all_paths = sorted(RAW_DIR.glob("*.jpg"), key=file_number)
    if not all_paths:
        raise FileNotFoundError(f"Aucune image .jpg trouvée dans {RAW_DIR}")

    eligible_paths: list[Path] = []
    excluded_paths: list[Path] = []
    for path in all_paths:
        bgr = read_bgr(path)
        if is_strictly_grayscale(bgr):
            excluded_paths.append(path)
        else:
            eligible_paths.append(path)

    # --- 2. Séparation aléatoire 80/20 (graine fixe) ---
    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(len(eligible_paths))
    n_train = int(len(eligible_paths) * (1.0 - VAL_RATIO))
    train_paths = sorted((eligible_paths[i] for i in permutation[:n_train]), key=file_number)
    val_paths = sorted((eligible_paths[i] for i in permutation[n_train:]), key=file_number)

    print(f"Images trouvées : {len(all_paths)}")
    print(f"Images couleur utilisables : {len(eligible_paths)} | exclues (niveaux de gris) : {len(excluded_paths)}")
    print(f"Découpage : train={len(train_paths)}, val={len(val_paths)} (seed={SEED})")

    # --- 3. Traitement et normalisation ---
    checks = new_checks()
    L_train, AB_train = fill_split(train_paths, checks)
    L_val, AB_val = fill_split(val_paths, checks)
    L_excluded, AB_excluded = fill_split(excluded_paths, checks)

    # --- 4. Sauvegarde compacte (un seul fichier .npz) ---
    np.savez_compressed(
        NPZ_PATH,
        L_train=L_train,
        AB_train=AB_train,
        L_val=L_val,
        AB_val=AB_val,
        L_excluded=L_excluded,
        AB_excluded=AB_excluded,
        train_files=np.array([p.name for p in train_paths]),
        val_files=np.array([p.name for p in val_paths]),
        excluded_files=np.array([p.name for p in excluded_paths]),
    )

    # --- 5. Vérifications sur les fichiers réellement sauvegardés ---
    with np.load(NPZ_PATH, allow_pickle=False) as data:
        keys = list(data.files)
        arrays = {k: data[k] for k in keys}
        names = {k: [str(x) for x in data[k]] for k in ("train_files", "val_files", "excluded_files")}

    expected_shapes = {
        "L_train": (len(train_paths), 1, IMG_SIZE, IMG_SIZE),
        "AB_train": (len(train_paths), 2, IMG_SIZE, IMG_SIZE),
        "L_val": (len(val_paths), 1, IMG_SIZE, IMG_SIZE),
        "AB_val": (len(val_paths), 2, IMG_SIZE, IMG_SIZE),
        "L_excluded": (len(excluded_paths), 1, IMG_SIZE, IMG_SIZE),
        "AB_excluded": (len(excluded_paths), 2, IMG_SIZE, IMG_SIZE),
    }
    for key, shape in expected_shapes.items():
        if arrays[key].shape != shape:
            raise RuntimeError(f"Forme inattendue pour {key}: {arrays[key].shape} != {shape}")
        if arrays[key].dtype != np.float32:
            raise RuntimeError(f"Type inattendu pour {key}: {arrays[key].dtype}")
        if not np.isfinite(arrays[key]).all():
            raise RuntimeError(f"Valeurs non finies (NaN/Inf) dans {key}")

    stats = {
        "L_train": array_stats(arrays["L_train"]),
        "L_val": array_stats(arrays["L_val"]),
        "A_train": array_stats(arrays["AB_train"][:, 0]),
        "B_train": array_stats(arrays["AB_train"][:, 1]),
        "A_val": array_stats(arrays["AB_val"][:, 0]),
        "B_val": array_stats(arrays["AB_val"][:, 1]),
        "L_excluded": array_stats(arrays["L_excluded"]),
        "A_excluded": array_stats(arrays["AB_excluded"][:, 0]),
        "B_excluded": array_stats(arrays["AB_excluded"][:, 1]),
    }
    all_l = np.concatenate([arrays["L_train"].ravel(), arrays["L_val"].ravel(),
                            arrays["L_excluded"].ravel()])
    all_ab = np.concatenate([arrays["AB_train"].ravel(), arrays["AB_val"].ravel(),
                             arrays["AB_excluded"].ravel()])
    ranges_ok = bool(all_l.min() >= 0.0 and all_l.max() <= 1.0
                     and all_ab.min() >= -1.0 and all_ab.max() <= 1.0)

    # Cohérence des listes de fichiers : partition complète des 749 images
    train_names = set(names["train_files"])
    val_names = set(names["val_files"])
    excluded_names = set(names["excluded_files"])
    all_names = {p.name for p in all_paths}
    overlap = (train_names & val_names) | (train_names & excluded_names) | (val_names & excluded_names)
    partition_ok = (
        not overlap
        and (train_names | val_names | excluded_names) == all_names
        and len(train_names) + len(val_names) + len(excluded_names) == len(all_names)
    )

    # --- 6. Indicateurs globaux de vérification ---
    n = checks["gray_n"]
    cov = n * checks["gray_sxy"] - checks["gray_sx"] * checks["gray_sy"]
    den = math.sqrt(
        max(n * checks["gray_sxx"] - checks["gray_sx"] ** 2, 0.0)
        * max(n * checks["gray_syy"] - checks["gray_sy"] ** 2, 0.0)
    )
    corr_l_gray = cov / den if den > 0 else float("nan")
    mae_l_gray = checks["gray_abs_diff_sum"] / n
    bgr_mae = checks["bgr_abs_sum"] / checks["bgr_count"]
    bgr_mse = checks["bgr_sq_sum"] / checks["bgr_count"]
    bgr_psnr = 10.0 * math.log10(255.0 ** 2 / bgr_mse) if bgr_mse > 0 else float("inf")

    npz_size_mb = NPZ_PATH.stat().st_size / (1024 * 1024)

    print("\n--- Vérifications numériques ---")
    for key, shape in expected_shapes.items():
        a = arrays[key]
        print(f"{key:12s} shape={shape} dtype={a.dtype} min={a.min():+.4f} max={a.max():+.4f} "
              f"mean={a.mean():+.4f} std={a.std():.4f}")
    print(f"Plages normalisées valides : {ranges_ok}")
    print(f"Partition train/val/exclu complète et sans chevauchement : {partition_ok}")
    print(f"Erreur max de dénormalisation (float32 -> uint8 LAB) : {checks['max_denorm_error']:.2e}")
    print(f"Aller-retour LAB->BGR : MAE={bgr_mae:.3f}/255, PSNR={bgr_psnr:.2f} dB, écart max={checks['bgr_max']}/255")
    print(f"Corrélation canal L / niveaux de gris (global) : {corr_l_gray:.4f}, MAE={mae_l_gray:.2f}/255")
    print(f"Taille du fichier .npz : {npz_size_mb:.2f} Mo")

    # --- 7. Métadonnées JSON ---
    metadata = {
        "projet": "AI Image Colorization Cloud Platform",
        "date_creation": datetime.now().isoformat(timespec="seconds"),
        "source": "data/raw/human_images",
        "fichier_donnees": "data/processed/dataset_128_lab.npz",
        "taille_image": [IMG_SIZE, IMG_SIZE],
        "espace_colorimetrique": "LAB (OpenCV 8 bits : L, a, b dans [0, 255], 128 = neutre pour a et b)",
        "chaine_de_traitement": [
            "cv2.imread(..., cv2.IMREAD_COLOR) -> image BGR",
            "cv2.resize(..., (128, 128), interpolation=cv2.INTER_AREA)",
            "cv2.cvtColor(..., cv2.COLOR_BGR2LAB)",
            "L_normalise = L_uint8 / 255.0  -> [0, 1]",
            "AB_normalise = (AB_uint8 - 128.0) / 128.0 -> [-1, 1]",
        ],
        "normalisation": {
            "L": "L_uint8 / 255.0 (intervalle [0, 1])",
            "A": "(A_uint8 - 128.0) / 128.0 (intervalle [-1, 1])",
            "B": "(B_uint8 - 128.0) / 128.0 (intervalle [-1, 1])",
            "valeur_neutre_AB": 0.0,
        },
        "format_tableaux": {
            "L_train": "float32, (N_train, 1, 128, 128), valeurs [0, 1]",
            "AB_train": "float32, (N_train, 2, 128, 128), canaux [A, B], valeurs [-1, 1]",
            "L_val": "float32, (N_val, 1, 128, 128), valeurs [0, 1]",
            "AB_val": "float32, (N_val, 2, 128, 128), canaux [A, B], valeurs [-1, 1]",
            "L_excluded": "float32, (N_exclu, 1, 128, 128)",
            "AB_excluded": "float32, (N_exclu, 2, 128, 128)",
        },
        "decoupage": {
            "graine": SEED,
            "ratio_validation_demande": VAL_RATIO,
            "methode": "permutation aléatoire (numpy default_rng) des images couleur, puis n_train = int(0.8 * N)",
            "train": len(train_paths),
            "validation": len(val_paths),
            "exclues": len(excluded_paths),
            "pourcentage_train": round(100.0 * len(train_paths) / len(eligible_paths), 2),
            "pourcentage_validation": round(100.0 * len(val_paths) / len(eligible_paths), 2),
        },
        "images_exclues": [
            {
                "fichier": p.name,
                "raison": "image strictement en niveaux de gris (R = G = B partout) : cible A = B = 0, inutilisable comme vérité terrain couleur",
            }
            for p in excluded_paths
        ],
        "cles_npz": keys,
        "stats": stats,
        "tailles_octets": {key: int(arrays[key].nbytes) for key in expected_shapes},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 8. Figure d'exemples ---
    examples = build_examples_figure()

    # --- 9. Rapport Markdown ---
    lines: list[str] = []
    add = lines.append
    add("# Rapport de prétraitement — Dataset images humaines (LAB 128×128)")
    add("")
    add(f"- **Date** : {datetime.now().strftime('%d/%m/%Y à %H:%M')}")
    add("- **Source (non modifiée)** : `data/raw/human_images/`")
    add("- **Données produites** : `data/processed/dataset_128_lab.npz` et `data/processed/metadata_pretraitement.json`")
    add(f"- **Figure de contrôle visuel** : `outputs/exemples_pretraitement.png`")
    add("")
    add("## 1. Chaîne de prétraitement")
    add("")
    add("1. Lecture de chaque image avec OpenCV (`cv2.imread`, mode couleur BGR).")
    add("2. Détection des images strictement en niveaux de gris (écartées du jeu supervisé).")
    add(f"3. Redimensionnement en **{IMG_SIZE}×{IMG_SIZE}** par interpolation `INTER_AREA`.")
    add("4. Conversion **BGR → LAB** (OpenCV 8 bits, `uint8`) : `L`, `A`, `B` ∈ [0, 255].")
    add("5. Normalisation : `L_norm = L / 255` ∈ [0, 1] ; `AB_norm = (AB − 128) / 128` ∈ [−1, 1].")
    add("6. Découpage aléatoire **80/20** entraînement / validation (graine fixe 42) sur les images couleur.")
    add("7. Stockage en `float32` au format PyTorch **NCHW** dans un unique fichier `.npz` compressé.")
    add("")
    add("## 2. Inventaire et découpage")
    add("")
    add("| Élément | Nombre |")
    add("|---|---|")
    add(f"| Images originales dans `data/raw/human_images/` | {len(all_paths)} |")
    add(f"| Images couleur utilisables | {len(eligible_paths)} |")
    add(f"| Images exclues du jeu supervisé (niveaux de gris) | {len(excluded_paths)} |")
    add(f"| **Entraînement (train)** | **{len(train_paths)}** ({fmt(100.0 * len(train_paths) / len(eligible_paths), 2)} %) |")
    add(f"| **Validation (val)** | **{len(val_paths)}** ({fmt(100.0 * len(val_paths) / len(eligible_paths), 2)} %) |")
    add("")
    if excluded_paths:
        add("Image(s) exclue(s) : " + ", ".join(f"`{p.name}`" for p in excluded_paths)
            + " — strictement en niveaux de gris (R = G = B), donc cible couleur nulle inutilisable.")
        add("")
    add(f"Partition complète et sans chevauchement entre train, val et exclu : **{'oui' if partition_ok else 'NON'}**.")
    add("")
    add("## 3. Tableaux produits")
    add("")
    add("| Clé dans le `.npz` | Forme | Type | Plage attendue | Contenu |")
    add("|---|---|---|---|---|")
    add(f"| `L_train` | {expected_shapes['L_train']} | float32 | [0, 1] | canal L normalisé (entrée CNN) |")
    add(f"| `AB_train` | {expected_shapes['AB_train']} | float32 | [−1, 1] | canaux A et B normalisés (cibles CNN) |")
    add(f"| `L_val` | {expected_shapes['L_val']} | float32 | [0, 1] | canal L normalisé (entrée CNN) |")
    add(f"| `AB_val` | {expected_shapes['AB_val']} | float32 | [−1, 1] | canaux A et B normalisés (cibles CNN) |")
    add(f"| `L_excluded` | {expected_shapes['L_excluded']} | float32 | [0, 1] | image exclue (niveaux de gris) |")
    add(f"| `AB_excluded` | {expected_shapes['AB_excluded']} | float32 | [−1, 1] | cibles de l'image exclue (A = B = 0) |")
    add("| `train_files`, `val_files`, `excluded_files` | listes de noms | str | — | noms des fichiers `img-*.jpg` correspondants |")
    add("")
    add(f"Taille du fichier compressé : **{fmt(npz_size_mb, 2)} Mo** (les images originales de 24,13 Mo ne sont pas dupliquées).")
    add("")
    add("## 4. Vérifications numériques")
    add("")
    add("| Vérification | Résultat |")
    add("|---|---|")
    add(f"| Formes, type float32 et absence de NaN/Inf | {'OK' if all(arrays[k].shape == s for k, s in expected_shapes.items()) else 'ÉCHEC'} |")
    add(f"| L dans [0, 1] et AB dans [−1, 1] sur les 749 images | {'OK' if ranges_ok else 'ÉCHEC'} (L : {fmt(float(all_l.min()), 4)} à {fmt(float(all_l.max()), 4)} ; AB : {fmt(float(all_ab.min()), 4)} à {fmt(float(all_ab.max()), 4)}) |")
    denorm_err = f"{checks['max_denorm_error']:.2e}".replace(".", ",")
    add(f"| Dénormalisation L/AB → uint8 LAB (erreur max) | {denorm_err} (≤ 1e-4 attendu) |")
    add(f"| Reconstruction LAB → BGR (aller-retour) | MAE = {fmt(bgr_mae, 3)}/255, écart max = {checks['bgr_max']}/255, PSNR = {fmt(bgr_psnr, 2)} dB |")
    add(f"| Corrélation canal L / niveaux de gris (0–255) | r = {fmt(corr_l_gray, 4)}, MAE = {fmt(mae_l_gray, 2)}/255 |")
    add("")
    add("**Statistiques des valeurs normalisées (après sauvegarde et rechargement) :**")
    add("")
    add("| Tableau | Min | Moyenne | Écart-type | Max |")
    add("|---|---|---|---|---|")
    for label, key in [
        ("L train", "L_train"), ("L validation", "L_val"),
        ("A train", "A_train"), ("B train", "B_train"),
        ("A validation", "A_val"), ("B validation", "B_val"),
        ("L exclue", "L_excluded"), ("A exclue", "A_excluded"), ("B exclue", "B_excluded"),
    ]:
        s = stats[key]
        add(f"| {label} | {fmt(s['min'], 4)} | {fmt(s['mean'], 4)} | {fmt(s['std'], 4)} | {fmt(s['max'], 4)} |")
    add("")
    add("## 5. Contrôle visuel")
    add("")
    add("![Exemples de prétraitement LAB](exemples_pretraitement.png)")
    add("")
    add("La figure montre, pour trois images (2 train, 1 validation) : l'originale 640×640, les niveaux de gris, "
        "le canal L normalisé, les canaux cibles A et B (échelles divergentes centrées sur 0) et la reconstruction LAB → RVB.")
    add("")
    add("| Exemple | Fichier | Chroma moyen | Corrélation L / gris | Écart moyen L / gris (8 bits) | PSNR reconstruction |")
    add("|---|---|---|---|---|---|")
    for ex in examples:
        add(f"| {ex['split']} | `{ex['file']}` | {fmt(ex['chroma_moyen'], 3)} | "
            f"{fmt(ex['corr_L_gray'], 4)} | {fmt(ex['mae_L_gray_8bit'], 2)}/255 | {fmt(ex['psnr_reconstruction_dB'], 2)} dB |")
    add("")
    add("## 6. Fichiers créés ou modifiés")
    add("")
    add("- **Créé** : `src/preprocess.py` (script de prétraitement réutilisable).")
    add("- **Créé** : `data/processed/dataset_128_lab.npz` (tableaux L/AB normalisés, train/val/exclu + listes de fichiers).")
    add("- **Créé** : `data/processed/metadata_pretraitement.json` (paramètres, découpage, statistiques).")
    add("- **Créé** : `outputs/exemples_pretraitement.png` (figure de contrôle visuel).")
    add("- **Créé** : `outputs/rapport_pretraitement.md` (ce rapport).")
    add("- **Modifié** : aucun fichier existant. Aucune image de `data/raw/human_images/` n'a été modifiée, déplacée ou supprimée.")
    add("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    # --- 10. Résumé console ---
    print("\n--- Exemples pour la figure ---")
    for ex in examples:
        print(f"{ex['split']:5s} {ex['file']:12s} chroma={ex['chroma_moyen']:.3f} "
              f"r(L,gris)={ex['corr_L_gray']:.4f} MAE(L,gris)={ex['mae_L_gray_8bit']:.2f}/255 "
              f"PSNR reconstructions={ex['psnr_reconstruction_dB']:.2f} dB")
    print("\nFichiers écrits :")
    for path in (NPZ_PATH, METADATA_PATH, FIGURE_PATH, REPORT_PATH):
        print(f" - {path} ({path.stat().st_size / 1024:.1f} Ko)")


if __name__ == "__main__":
    main()
