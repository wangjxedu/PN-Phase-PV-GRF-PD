"""PyTorch End-to-End Deep Learning Baselines (Supplementary Note 1.2).

Architectures evaluated on unloaded-baseline three-axis step tensors [B, 3, 150]:
  1. MultiScale1DCNN: 3 dilated Conv1d-BN-GELU blocks (3->24->24->24, k=5/5/3, d=1/2/4)
  2. CNNBiLSTMAttention: 2 Conv1d-BN-ReLU-MaxPool blocks + 2-layer BiLSTM (128) + temporal attention
  3. FourLayerBNMLP: 450 -> 1024 -> 512 -> 256 -> 2 (~1.1M parameters)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MultiScale1DCNN(nn.Module):
    def __init__(self, in_ch: int = 3, width: int = 24, dropout: float = 0.20):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_ch, width, kernel_size=5, padding=2, dilation=1),
            nn.BatchNorm1d(width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(width * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block3(self.block2(self.block1(x)))
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=1)
        return self.head(pooled).squeeze(-1)


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, in_ch: int = 3, lstm_hidden: int = 128, dropout: float = 0.10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.bilstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).transpose(1, 2)  # [B, T', 64]
        h, _ = self.bilstm(h)             # [B, T', 256]
        w = torch.softmax(self.attn(h), dim=1)
        ctx = torch.sum(w * h, dim=1)
        return self.head(ctx)


class FourLayerBNMLP(nn.Module):
    def __init__(self, in_dim: int = 450, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.size(0), -1))
