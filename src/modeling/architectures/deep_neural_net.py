"""
src/modeling/architectures/deep_neural_net.py
---------------------------------------------
[Modeling > Architectures: Mạng Nơ-ron Sâu PyTorch (Deep Residual MLP)]
Mạng nơ-ron học sâu với các khối kết nối tắt (Residual Blocks),
Batch Normalization và Dropout giúp tránh triệt tiêu đạo hàm,
học được các tương tác phi tuyến tính phức tạp giữa khí tượng và FWI.
"""

from typing import Tuple, List, Optional
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Khối dư thừa (Residual Block) với 2 tầng Dense và Skip Connection."""

    def __init__(self, hidden_dim: int, dropout_rate: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim)
        )
        self.activation = nn.LeakyReLU(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.block(x)
        out += residual
        return self.activation(out)


class WildfireResMLP(nn.Module):
    """Kiến trúc mạng học sâu Residual MLP phân loại nguy cơ cháy rừng."""

    def __init__(
        self,
        input_dim: int = 18,
        hidden_dim: int = 128,
        num_blocks: int = 3,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        # Tầng chiếu đầu vào
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout_rate)
        )

        # Các khối Residual sâu
        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout_rate=dropout_rate)
            for _ in range(num_blocks)
        ])

        # Tầng xuất xác suất đầu ra
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 1)  # Logits đầu ra (chưa qua Sigmoid để ổn định số học BCEWithLogitsLoss)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.input_layer(x)
        for block in self.res_blocks:
            out = block(out)
        logits = self.output_head(out)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Xuất xác suất cháy [0, 1]."""
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
        return probs
