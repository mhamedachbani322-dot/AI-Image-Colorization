# -*- coding: utf-8 -*-
"""Modèle CNN léger Encoder-Decoder avec Skip Connections et Tanh sur la sortie.

Architecture proposée :
- Encodeur : 4 blocs ConvBlock (avec BatchNorm + ReLU) et 3 MaxPool2d.
- Décodeur : 3 upsamplings + 3 blocs ConvBlock intermédiaires, avec des
  Skip Connections (concaténation avec les features d'encodeur).
- Dernière couche : Conv2d (80 -> 2) suivie directement de Tanh.
  Aucune ReLU après cette convolution.

Résolution : 128x128.
Entrée : (N, 1, 128, 128) en L normalisé [0, 1].
Sortie : (N, 2, 128, 128) en A/B normalisés [-1, 1].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolution 3x3 (padding=1) + BatchNorm + ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        return self.relu(x)


class EncoderDecoderCNN(nn.Module):
    """CNN Encoder-Decoder avec Skip Connections, sortie Tanh."""

    def __init__(self, in_channels: int = 1, out_channels: int = 2):
        super().__init__()

        # Encodeur
        self.enc_conv_0 = ConvBlock(in_channels, 64)
        self.enc_pool_0 = nn.MaxPool2d(2)
        self.enc_conv_1 = ConvBlock(64, 32)
        self.enc_pool_1 = nn.MaxPool2d(2)
        self.enc_conv_2 = ConvBlock(32, 16)
        self.enc_pool_2 = nn.MaxPool2d(2)
        self.enc_conv_3 = ConvBlock(16, 16)

        # Détecteur intermédiaire
        # D1 : concat(16 channels after upsample, 16 channels skip) = 32 -> 16
        self.dec_conv_0 = ConvBlock(32, 16)
        # D2 : concat(16 channels after upsample, 32 channels skip) = 48 -> 16
        self.dec_conv_1 = ConvBlock(48, 16)

        # Dernière convolution: 80 -> 2, puis Tanh (pas de ReLU, pas de BN)
        self.final_conv = nn.Conv2d(80, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encodeur
        x = self.enc_conv_0(x)          # (B, 64, 128, 128)
        s0 = x                          # skip niveau 128
        x = self.enc_pool_0(x)         # (B, 64, 64, 64)
        x = self.enc_conv_1(x)         # (B, 32, 64, 64)
        s1 = x                          # skip niveau 64
        x = self.enc_pool_1(x)         # (B, 32, 32, 32)
        x = self.enc_conv_2(x)         # (B, 16, 32, 32)
        s2 = x                          # skip niveau 32
        x = self.enc_pool_2(x)         # (B, 16, 16, 16)
        x = self.enc_conv_3(x)         # (B, 16, 16, 16)
        s3 = x                          # skip niveau 16

        # Détecteur avec skip connections
        # s3 -> upsample -> concat avec s2 : (B, 32, 32, 32)
        s3_up = F.interpolate(
            s3, size=s2.shape[-2:], mode="bilinear", align_corners=False
        )
        x = torch.cat([s3_up, s2], dim=1)  # 16 + 16 = 32
        x = self.dec_conv_0(x)            # (B, 16, 32, 32)

        # x -> upsample -> concat avec s1 : (B, 16 + 32 = 48, 64, 64)
        x_up = F.interpolate(
            x, size=s1.shape[-2:], mode="bilinear", align_corners=False
        )
        x = torch.cat([x_up, s1], dim=1)  # 16 + 32 = 48
        x = self.dec_conv_1(x)            # (B, 16, 64, 64)

        # x -> upsample -> concat avec s0 : (B, 16 + 64 = 80, 128, 128)
        x_up = F.interpolate(
            x, size=s0.shape[-2:], mode="bilinear", align_corners=False
        )
        x = torch.cat([x_up, s0], dim=1)  # 16 + 64 = 80
        x = self.final_conv(x)           # (B, 2, 128, 128)

        # Tanh uniquement sur la sortie finale
        x = torch.tanh(x)
        return x


def create_model() -> EncoderDecoderCNN:
    """Instancie le modèle (entraînable prêt à être optimisé)."""
    return EncoderDecoderCNN()


if __name__ == "__main__":
    # Petit test de création et de dimensions (aucun entraînement).
    model = create_model()
    batch_size = 2
    dummy = torch.zeros(batch_size, 1, 128, 128)
    out = model(dummy)
    print("output shape:", tuple(out.shape))
    assert out.shape == (batch_size, 2, 128, 128)
