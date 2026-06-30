"""
train_pretrain.py - SimCLR 自监督预训练
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from dataset import CIFAR10SimCLR
from model import SimCLRModel
from loss import nt_xent_loss


def train_pretrain(
    data_dir='./data',
    n_samples=1000,
    batch_size=64,
    epochs=3,
    lr=1e-3,
    temperature=0.5,
    save_dir='./results',
    log_dir='./logs'
):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建日志文件
    log_file = os.path.join(log_dir, f'pretrain_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    
    def log(msg):
        print(msg)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    
    log(f'===== SimCLR 预训练日志 =====')
    log(f'时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    log(f'数据量: {n_samples}, batch_size: {batch_size}, epochs: {epochs}, lr: {lr}, temperature: {temperature}')
    log('=' * 50)
    
    # 1. 数据集
    log(f'加载预训练数据集 ({n_samples} 张图片)...')
    train_dataset = CIFAR10SimCLR(root=data_dir, n_samples=n_samples, train=True)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0
    )
    log(f'数据集大小: {len(train_dataset)}, 批次数: {len(train_loader)}')
    
    # 2. 模型
    model = SimCLRModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # 3. 训练
    log(f'\n开始预训练: epochs={epochs}, batch_size={batch_size}, lr={lr}')
    log('-' * 50)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, (view1, view2, _) in enumerate(train_loader):
            z1 = model(view1)
            z2 = model(view2)
            loss = nt_xent_loss(z1, z2, temperature=temperature)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                log(f'  Epoch {epoch+1}, Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}')
        
        avg_loss = epoch_loss / len(train_loader)
        log(f'Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}')
    
    log('-' * 50)
    log('预训练完成!')
    
    # 4. 保存 encoder
    save_path = os.path.join(save_dir, 'encoder_pretrain.pth')
    torch.save({
        'epoch': epochs,
        'encoder_state_dict': model.encoder.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
    }, save_path)
    log(f'模型已保存到: {save_path}')
    log(f'日志已保存到: {log_file}')
    
    return model, avg_loss


if __name__ == '__main__':
    train_pretrain(
        data_dir='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/data',
        n_samples=2000,
        batch_size=64,
        epochs=10,
        lr=1e-3,
        temperature=0.5,
        save_dir='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/results',
        log_dir='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/logs'
    )