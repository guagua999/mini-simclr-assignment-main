"""
dataset.py - CIFAR-10 数据加载 + SimCLR 双视图数据增强
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset, DataLoader


class CIFAR10SimCLR(torch.utils.data.Dataset):
    """
    返回同一张图像的两种随机增强视图 (view1, view2)
    以及原始标签（用于 linear probe 阶段）
    """

    def __init__(self, root, n_samples=1000, train=True):
        """
        Args:
            root: 数据集保存路径
            n_samples: 使用多少张图片（最低要求1000）
            train: True=训练集，False=测试集
        """
        # 加载完整 CIFAR-10
        self.full_dataset = datasets.CIFAR10(
            root=root,
            train=train,
            download=True
        )
        
        # 只使用前 n_samples 张
        self.subset = Subset(self.full_dataset, range(n_samples))
        
        # SimCLR 数据增强（至少3种，这里实现了4种）
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),  # 随机裁剪
            transforms.RandomHorizontalFlip(p=0.5),               # 随机水平翻转
            transforms.ColorJitter(                               # 颜色抖动
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1
            ),
            transforms.RandomGrayscale(p=0.2),                    # 随机灰度化
            transforms.ToTensor(),                                # 转为 Tensor
        ])
        
        # Linear probe 用的简单 transform（只做归一化）
        self.simple_transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def __getitem__(self, idx):
        """
        返回: (view1, view2, label)
        - view1: 第一个随机增强视图
        - view2: 第二个随机增强视图  
        - label: 原始标签（不用于预训练，只用于 linear probe）
        """
        img, label = self.subset[idx]
        
        # 对同一张图做两次随机增强
        view1 = self.augment(img)
        view2 = self.augment(img)
        
        return view1, view2, label

    def __len__(self):
        return len(self.subset)


class CIFAR10LinearProbe(torch.utils.data.Dataset):
    """
    Linear Probe 用的数据集，只返回单张图片和标签
    """

    def __init__(self, root, n_samples=1000, train=True):
        self.full_dataset = datasets.CIFAR10(
            root=root,
            train=train,
            download=True
        )
        self.subset = Subset(self.full_dataset, range(n_samples))
        
        # Linear probe 阶段的数据增强（尽量简单）
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.subset)


# 测试用
if __name__ == '__main__':
    # 预训练数据：1000张
    pretrain_data = CIFAR10SimCLR(root='/datamini-simclr-assignment-main\data', n_samples=2000, train=True)
    print(f'预训练数据集大小: {len(pretrain_data)}')
    
    # Linear probe 训练数据：1000张
    probe_train_data = CIFAR10LinearProbe(root='mini-simclr-assignment-main\data', n_samples=2000, train=True)
    print(f'Linear Probe 训练集大小: {len(probe_train_data)}')
    
    # 测试数据：1000张
    test_data = CIFAR10LinearProbe(root='mini-simclr-assignment-main\data', n_samples=2000, train=False)
    print(f'测试集大小: {len(test_data)}')
    
    # 测试加载一个 batch
    loader = DataLoader(pretrain_data, batch_size=64, shuffle=True)
    view1, view2, labels = next(iter(loader))
    print(f'view1 shape: {view1.shape}')   # torch.Size([64, 3, 32, 32])
    print(f'view2 shape: {view2.shape}')   # torch.Size([64, 3, 32, 32])
    print(f'labels shape: {labels.shape}') # torch.Size([64])
