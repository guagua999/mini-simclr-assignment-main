"""
loss.py - NT-Xent Contrastive Loss 实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent_loss(z1, z2, temperature=0.5):
    """
    计算 NT-Xent Loss（对比学习损失）
    
    Args:
        z1: (N, 128) view1 的 projection
        z2: (N, 128) view2 的 projection
        temperature: 温度参数，控制分布 sharpness
    
    Returns:
        loss: 标量
    """
    N = z1.shape[0]
    
    # 1. 拼接两个视图
    z = torch.cat([z1, z2], dim=0)  # (2N, 128)
    
    # 2. 计算 pairwise cosine similarity（注意 clamp 防止溢出）
    z = F.normalize(z, dim=1)  # 确保是单位向量
    similarity = torch.mm(z, z.t())  # (2N, 2N)，等价于 cosine similarity
    similarity = torch.clamp(similarity, min=-1.0, max=1.0)  # 防止数值溢出
    
    # 3. 用 temperature 缩放
    sim = similarity / temperature
    
    # 4. 掩码：对角线是自身对自身，排除掉
    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, float('-inf'))
    
    # 5. 正样本：view1[i] 与 view2[i]，view2[i] 与 view1[i]
    labels = torch.arange(N, device=z.device)
    
    # view1 的正样本在 sim[:N, N:]（第 i 行第 i+N 列）
    # view2 的正样本在 sim[N:, :N]（第 i+N 行第 i 列）
    loss = F.cross_entropy(sim[:N, N:], labels) + \
           F.cross_entropy(sim[N:, :N], labels)
    
    return loss / 2


class NTXentLoss(nn.Module):
    """
    NT-Xent Loss 模块封装
    """
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        return nt_xent_loss(z1, z2, self.temperature)


# 测试用
if __name__ == '__main__':
    torch.manual_seed(42)
    z1 = torch.randn(4, 128)
    z2 = torch.randn(4, 128)
    
    loss = nt_xent_loss(z1, z2, temperature=0.5)
    print(f"z1 shape: {z1.shape}")
    print(f"z2 shape: {z2.shape}")
    print(f"NT-Xent Loss: {loss.item():.4f}")