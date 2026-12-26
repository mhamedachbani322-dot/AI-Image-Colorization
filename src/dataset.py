# -*- coding: utf-8 -*-
"""Chargement des données prétraitées (dataset_128_lab.npz).

Ce module ne fait qu'exposer les tableaux déjà normalisés :
- L_train / L_val : entrée CNN (canal L, formes (N, 1, 128, 128)).
- AB_train / AB_val : cibles CNN (canaux A et B, formes (N, 2, 128, 128)).
- train_files, val_files, excluded_files : noms des images correspondants.

Il ne charge pas le modèle, n'entraîne rien et ne télécharge rien.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_128_lab.npz"


def load_dataset() -> dict:
    """Charge le .npz et retourne un dictionnaire avec les tableaux et listes."""
    with np.load(DATA_PATH, allow_pickle=False) as data:
        return {
            "L_train": data["L_train"],
            "AB_train": data["AB_train"],
            "L_val": data["L_val"],
            "AB_val": data["AB_val"],
            "train_files": [str(x) for x in data["train_files"]],
            "val_files": [str(x) for x in data["val_files"]],
            "excluded_files": [str(x) for x in data["excluded_files"]],
        }
