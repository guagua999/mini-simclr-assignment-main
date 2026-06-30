"""
model.py - SimCLR 模型：CNN Encoder + Projection Head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNEncoder(nn.Module):
    """
    简单 CNN Encoder，用于 CIFAR-10 (32x32)
    输出 256 维图像表征向量
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 32x32 -> 16x16
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 16x16 -> 8x8
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 8x8 -> 4x4
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # 4x4 -> 1x1

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        x = x.squeeze(-1).squeeze(-1)  # (B, 256)
        return x


class ProjectionHead(nn.Module):
    """
    Projection Head：256 -> 512 -> 128
    将特征映射到对比学习空间
    """

    def __init__(self, in_dim=256, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        x = self.net(x)
        return F.normalize(x, dim=1)  # L2 normalize


class SimCLRModel(nn.Module):
    """
    完整的 SimCLR 模型
    输入一批图片的两个视图，返回对应的 projection
    """

    def __init__(self, encoder=None, projection_head=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else CNNEncoder()
        self.projection_head = projection_head if projection_head is not None else ProjectionHead()

    def forward(self, x):
        """
        Args:
            x: (B, 3, 32, 32) 图片
        Returns:
            z: (B, 128) L2 归一化后的 projection 向量
        """
        features = self.encoder(x)      # (B, 256)
        projection = self.projection_head(features)  # (B, 128)
        return projection

    def get_features(self, x):
        """
        获取原始特征（用于 linear probe）
        不经过 projection head
        """
        return self.encoder(x)


# 测试用
if __name__ == '__main__':
    # 测试模型
    model = SimCLRModel()
    print("模型结构:")
    print(model)
    print()

    # 测试输入
    x = torch.randn(32, 3, 32, 32)  # 32张图
    z = model(x)
    print(f"输入 shape: {x.shape}")
    print(f"Projection shape: {z.shape}")  # 应该是 (32, 128)
    print(f"L2 范数（应该接近1）: {z.norm(dim=1).mean():.4f}")