# -*- coding: utf-8 -*-
"""Entraînement très court (smoke test) d'un epoch, uniquement sur CPU.

Constantes :
- EPOCHS = 1 (à ne pas augmenter automatiquement)
- BATCH_SIZE = 4 (sûr pour la configuration CPU / RAM donnée)
- Optimiseur : Adam
- Loss : MSELoss
- Device : CPU

Ce script charge les données prétraitées déjà normalisées, entraîne le CNN
sur le batch d'entraînement, évalue la loss de validation, vérifie que les
poids changent, puis sauvegarde :
- le modèle : models/cnn_colorization.pth
- les courbes : outputs/training_curves.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.utils.data

# Python 3.13 / Torch CPU
sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "cnn_colorization.pth"
CURVES_PATH = OUTPUT_DIR / "training_curves.json"

# Configuration du test (court)
EPOCHS = 1
BATCH_SIZE = 4

# Import des modules du projet
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_dataset  # noqa: E402
from src.model import create_model  # noqa: E402


def build_loaders(dataset: dict, batch_size: int):
    """Construit les DataLoader d'entraînement et de validation."""
    x_train = torch.from_numpy(dataset["L_train"])
    y_train = torch.from_numpy(dataset["AB_train"])
    x_val = torch.from_numpy(dataset["L_val"])
    y_val = torch.from_numpy(dataset["AB_val"])

    train_dataset = torch.utils.data.TensorDataset(x_train, y_train)
    val_dataset = torch.utils.data.TensorDataset(x_val, y_val)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size
    )
    return train_loader, val_loader


def train_one_epoch(model, train_loader, criterion, optimizer):
    """Un epoch d'entraînement ; retourne la loss moyenne des batches."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x, y in train_loader:
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    if n_batches == 0:
        raise RuntimeError("Le loader d'entraînement est vide.")
    return total_loss / n_batches


def evaluate(model, val_loader, criterion):
    """Calcule la loss moyenne sur le set de validation (mode éval)."""
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in val_loader:
            out = model(x)
            loss = criterion(out, y)
            losses.append(loss.item())
    if not losses:
        raise RuntimeError("Le loader de validation est vide.")
    return sum(losses) / len(losses)


def count_changed_parameters(model, initial_state):
    """Compte le nombre de tenseurs dont le poids a changé."""
    changed = 0
    current = model.state_dict()
    for key in initial_state:
        if not torch.equal(initial_state[key], current[key]):
            changed += 1
    return changed


def main() -> None:
    torch.manual_seed(42)

    # Chargement des données prétraitées
    dataset = load_dataset()
    print("Clés chargées :", sorted(dataset.keys()))

    # Constantes
    device = torch.device("cpu")
    model = create_model()
    model.to(device)

    # Optimiseur et perte
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.MSELoss()

    # Sauvegarde des poids initiaux pour la vérification "poids changent"
    initial_state = {k: v.clone() for k, v in model.state_dict().items()}

    # DataLoaders
    train_loader, val_loader = build_loaders(dataset, BATCH_SIZE)

    # Entraînement (1 epoch seulement)
    curves = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss = evaluate(model, val_loader, criterion)
        curves.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        print(f"Epoch {epoch} : train_loss = {train_loss:.6f}, val_loss = {val_loss:.6f}")

    # Vérification que les poids ont changé
    changed = count_changed_parameters(model, initial_state)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Poids modifiés : {changed}/{len(initial_state)} tenseurs (total paramètres : {total_params})")

    # Sauvegarde du modèle
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Modèle sauvegardé : {MODEL_PATH}")

    # Sauvegarde des courbes
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CURVES_PATH.write_text(
        json.dumps(curves, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Courbes enregistrées : {CURVES_PATH}")


if __name__ == "__main__":
    main()
