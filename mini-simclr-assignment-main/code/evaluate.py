"""
evaluate.py - 测试集预测结果展示
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dataset import CIFAR10LinearProbe
from model import CNNEncoder


# CIFAR-10 类别名称
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def visualize_predictions(encoder_path, linear_probe_path, data_dir='./data', n_images=5):
    """
    展示测试图片的预测结果
    """
    # 创建报告目录
    report_dir = 'C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/report'
    os.makedirs(report_dir, exist_ok=True)
    
    # 1. 加载模型
    print('加载模型...')
    encoder = CNNEncoder()
    linear_probe = nn.Linear(256, 10)
    
    encoder.load_state_dict(torch.load(encoder_path, map_location='cpu')['encoder_state_dict'])
    linear_probe.load_state_dict(torch.load(linear_probe_path, map_location='cpu')['linear_probe_state_dict'])
    
    encoder.eval()
    linear_probe.eval()
    print('模型加载完成')
    
    # 2. 加载测试数据
    test_dataset = CIFAR10LinearProbe(root=data_dir, n_samples=n_images, train=False)
    test_loader = DataLoader(test_dataset, batch_size=n_images, shuffle=False)
    
    images, labels = next(iter(test_loader))
    
    # 3. 预测
    with torch.no_grad():
        features = encoder(images)
        outputs = linear_probe(features)
        _, predictions = outputs.max(1)
    
    # 4. 可视化
    fig, axes = plt.subplots(1, n_images, figsize=(15, 3))
    if n_images == 1:
        axes = [axes]
    
    for i, (ax, img, label, pred) in enumerate(zip(axes, images, labels, predictions)):
        img_np = img.numpy().transpose(1, 2, 0)
        img_np = np.clip(img_np, 0, 1)
        
        ax.imshow(img_np)
        ax.axis('off')
        
        true_class = CIFAR10_CLASSES[label.item()]
        pred_class = CIFAR10_CLASSES[pred.item()]
        
        if label.item() == pred.item():
            color = 'green'
            status = 'Correct'
        else:
            color = 'red'
            status = 'Wrong'
        
        ax.set_title(f'{status}\nTrue: {true_class}\nPred: {pred_class}', color=color, fontsize=10)
    
    plt.tight_layout()
    
    # 保存到 report 目录
    save_path = os.path.join(report_dir, 'prediction_results.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'预测结果图已保存到: {save_path}')
    plt.show()


if __name__ == '__main__':
    visualize_predictions(
        encoder_path='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/results/encoder_pretrain.pth',
        linear_probe_path='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/results/linear_probe_result.pth',
        data_dir='C:/Users/16011/Desktop/mini-simclr-assignment-main/mini-simclr-assignment-main/data',
        n_images=5
    )