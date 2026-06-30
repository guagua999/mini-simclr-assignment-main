"""
train_linear_probe.py - Linear Probe 训练与评估
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from dataset import CIFAR10LinearProbe
from model import CNNEncoder


def train_linear_probe(
    encoder_path='./results/encoder_pretrain.pth',
    data_dir='./data',
    n_train=1000,
    n_test=1000,
    batch_size=64,
    epochs=3,
    lr=1e-3,
    save_dir='./results',
    log_dir='./logs'
):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建日志文件
    log_file = os.path.join(log_dir, f'linear_probe_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    
    def log(msg):
        print(msg)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    
    log(f'===== Linear Probe 日志 =====')
    log(f'时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    log(f'训练数据: {n_train}, 测试数据: {n_test}, epochs: {epochs}, lr: {lr}')
    log('=' * 50)
    
    # 1. 加载数据
    log(f'加载数据: 训练集 {n_train} 张, 测试集 {n_test} 张...')
    train_dataset = CIFAR10LinearProbe(root=data_dir, n_samples=n_train, train=True)
    test_dataset = CIFAR10LinearProbe(root=data_dir, n_samples=n_test, train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    log(f'训练批次数: {len(train_loader)}, 测试批次数: {len(test_loader)}')
    
    # 2. 加载预训练 encoder
    log(f'\n加载预训练 encoder...')
    encoder = CNNEncoder()
    checkpoint = torch.load(encoder_path, map_location='cpu')
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    log('Encoder 已冻结')
    
    # 3. Linear Probe
    linear_probe = nn.Linear(256, 10)
    optimizer = torch.optim.Adam(linear_probe.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # 4. 训练 Linear Probe
    log(f'\n开始 Linear Probe 训练: epochs={epochs}')
    log('-' * 50)
    
    # 记录 loss 和 accuracy
    train_losses = []
    train_accs = []
    
    linear_probe.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            with torch.no_grad():
                features = encoder(images)
            
            outputs = linear_probe(features)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = epoch_loss / len(train_loader)
        acc = 100.0 * correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)
        log(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Acc: {acc:.2f}%')
    
    log('-' * 50)
    log('Linear Probe 训练完成!')
    
    # 5. 测试集评估
    log('\n在测试集上评估...')
    linear_probe.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            features = encoder(images)
            outputs = linear_probe(features)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    test_acc = 100.0 * correct / total
    log(f'测试集准确率: {test_acc:.2f}%')
    
    # 6. 保存结果
    result_path = os.path.join(save_dir, 'linear_probe_result.pth')
    torch.save({
        'linear_probe_state_dict': linear_probe.state_dict(),
        'result': {
            'n_train': n_train,
            'n_test': n_test,
            'epochs': epochs,
            'test_acc': test_acc,
        },
    }, result_path)
    log(f'结果已保存到: {result_path}')
    
    # 7. 保存结果摘要到文本文件
    summary_path = os.path.join(save_dir, 'results_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('===== SimCLR 实验结果摘要 =====\n')
        f.write(f'预训练数据量: {n_train} 张\n')
        f.write(f'Linear Probe 训练数据量: {n_train} 张\n')
        f.write(f'测试数据量: {n_test} 张\n')
        f.write(f'Linear Probe epochs: {epochs}\n')
        f.write(f'Batch size: {batch_size}\n')
        f.write(f'学习率: {lr}\n')
        f.write(f'测试集准确率: {test_acc:.2f}%\n')
        f.write('=' * 40 + '\n')
    log(f'结果摘要已保存到: {summary_path}')
    
    # 8. 生成 Loss 和 Accuracy 曲线图
    report_dir = 'C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/report'
    os.makedirs(report_dir, exist_ok=True)
    
    epochs_range = range(1, epochs + 1)
    
    # 图1: Loss 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_losses, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Linear Probe Training Loss', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_curve_path = os.path.join(report_dir, 'loss_curve.png')
    plt.savefig(loss_curve_path, dpi=150, bbox_inches='tight')
    plt.close()
    log(f'Loss 曲线已保存到: {loss_curve_path}')
    
    # 图2: Accuracy 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_accs, 'g-o', linewidth=2, markersize=8)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Linear Probe Training Accuracy', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    acc_curve_path = os.path.join(report_dir, 'accuracy_curve.png')
    plt.savefig(acc_curve_path, dpi=150, bbox_inches='tight')
    plt.close()
    log(f'Accuracy 曲线已保存到: {acc_curve_path}')
    
    log(f'日志已保存到: {log_file}')
    
    return test_acc


if __name__ == '__main__':
    test_acc = train_linear_probe(
        encoder_path='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/results/encoder_pretrain.pth',
        data_dir='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/data',
        n_train=2000,
        n_test=1000,
        batch_size=64,
        epochs=6,
        lr=1e-3,
        save_dir='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/results',
        log_dir='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/logs'
    )