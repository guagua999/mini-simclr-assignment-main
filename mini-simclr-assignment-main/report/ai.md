# SimCLR 复现 - AI 问答记录

## Q1: 如何下载数据集？

**A:**

PyTorch 的 `torchvision.datasets.CIFAR10` 可以自动下载数据集，无需手动下载。

```python
from torchvision.datasets import CIFAR10
import torchvision.transforms as T

# 数据集会自动下载到 ./data 目录
train_dataset = CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=T.ToTensor()
)

test_dataset = CIFAR10(
    root='./data', 
    train=False,
    download=True,
    transform=T.ToTensor()
)

print(f"训练集: {len(train_dataset)} 张图片")  # 50000
print(f"测试集: {len(test_dataset)} 张图片")  # 10000
```

首次运行训练脚本时设置 `download=True`，数据集只会下载一次，之后会自动从本地读取。

---

## Q2: 数据增强想用 4 种增强：随机剪裁、水平翻转、颜色抖动、随机灰度化

**A:**

## 4 种数据增强的实现

```python
import torchvision.transforms as T

# SimCLR 的数据增强策略
train_transform = T.Compose([
    T.RandomResizedCrop(32, scale=(0.8, 1.0)),  # 1. 随机剪裁
    T.RandomHorizontalFlip(p=0.5),               # 2. 水平翻转
    T.ColorJitter(brightness=0.4,                # 3. 颜色抖动
                  contrast=0.4,
                  saturation=0.4,
                  hue=0.1),
    T.RandomGrayscale(p=0.2),                    # 4. 随机灰度化
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])
```

## 生成双视图的写法

```python
def get_two_views(img):
    view1 = train_transform(img)
    view2 = train_transform(img)
    return view1, view2
```

## 在 DataLoader 中使用

由于 `torchvision.datasets.CIFAR10` 默认只接受单个 transform，返回两个视图需要自定义 Dataset：

```python
from torch.utils.data import Dataset

class TwoViewDataset(Dataset):
    def __init__(self, cifar_dataset, transform):
        self.cifar_dataset = cifar_dataset
        self.transform = transform
    
    def __getitem__(self, idx):
        img, label = self.cifar_dataset[idx]
        view1, view2 = self.transform(img)
        return (view1, view2), label
    
    def __len__(self):
        return len(self.cifar_dataset)
```

这样 `DataLoader` 返回的每个 batch 就是 `((view1, view2), labels)` 的形式。

---

## Q3: 模型部分想使用 CNN Encoder + Projection Head

**A:**

## 1. CNN Encoder

```python
import torch
import torch.nn as nn

class CNNEncoder(nn.Module):
    """CNN Encoder，适合 CIFAR-10 32x32 输入"""
    
    def __init__(self, feature_dim=128):
        super().__init__()
        
        self.conv_layers = nn.Sequential(
            # Block 1: 32 -> 16
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 2: 16 -> 8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 3: 8 -> 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 4: 4 -> 2
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, feature_dim)
    
    def forward(self, x):
        x = self.conv_layers(x)      # [B, 512, 2, 2]
        x = self.global_pool(x)      # [B, 512, 1, 1]
        x = torch.flatten(x, 1)      # [B, 512]
        x = self.fc(x)               # [B, feature_dim]
        return x
```

输出维度：`feature_dim`（默认 128）

## 2. Projection Head

```python
class ProjectionHead(nn.Module):
    """MLP Projection Head: feature_dim -> hidden_dim -> output_dim"""
    
    def __init__(self, feature_dim=128, hidden_dim=512, output_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.mlp(x)
```

## 3. 完整 SimCLR 模型

```python
class SimCLRModel(nn.Module):
    """完整的 SimCLR 模型"""
    
    def __init__(self, feature_dim=128, hidden_dim=512, output_dim=128):
        super().__init__()
        self.encoder = CNNEncoder(feature_dim=feature_dim)
        self.projection_head = ProjectionHead(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim
        )
    
    def forward(self, x):
        h = self.encoder(x)           # 原始特征 [B, 128]
        z = self.projection_head(h)   # 投影特征 [B, 128]
        return h, z
```

## 使用示例

```python
# 创建模型
model = SimCLRModel(feature_dim=128, hidden_dim=512, output_dim=128)

# 假设有输入
x = torch.randn(4, 3, 32, 32)  # batch_size=4

h, z = model(x)
print(f"原始特征 h shape: {h.shape}")   # [4, 128]
print(f"投影特征 z shape: {z.shape}")   # [4, 128]
```

---

## Q4: NT-Xent Contrastive Loss 该如何实现？

**A:**

## NT-Xent Loss 核心思想

对于 batch 内的 2N 个增强样本，每张图像的两个视图是正样本对，其他都是负样本。

```
Batch = [x1_view1, x2_view1, ..., xN_view1, x1_view2, x2_view2, ..., xN_view2]
         └───── 正样本对 ─────┘              └───── 正样本对 ─────┘
         
对于 x1_view1，它的正样本是 x1_view2，负样本是其他 2N-2 个样本
```

## 逐步实现

```python
import torch
import torch.nn.functional as F

def nt_xent_loss(z_i, z_j, temperature=0.5):
    """
    Args:
        z_i: view1 的投影向量, shape [N, D]
        z_j: view2 的投影向量, shape [N, D]
        temperature: 温度系数
    Returns:
        loss: scalar
    """
    N = z_i.shape[0]
    
    # Step 1: 拼接两个视图的投影
    # z 包含 2N 个样本，前 N 个是 view1，后 N 个是 view2
    z = torch.cat([z_i, z_j], dim=0)  # [2N, D]
    
    # Step 2: L2 归一化
    z = F.normalize(z, p=2, dim=1)
    
    # Step 3: 计算 pairwise cosine similarity
    # sim[i,j] = cos(z_i, z_j) = z_i · z_j / (||z_i|| * ||z_j||)
    # 归一化后就是 dot product
    sim_matrix = torch.matmul(z, z.T)  # [2N, 2N]
    
    # Step 4: 除以 temperature
    sim_matrix = sim_matrix / temperature
    
    # Step 5: 创建 labels
    # 第 i 个样本（view1）的正样本是第 i+N 个（view2）
    # 第 i+N 个样本（view2）的正样本是第 i 个（view1）
    # 所以 labels = [0, 1, 2, ..., N-1, 0, 1, 2, ..., N-1]
    labels = torch.arange(N, device=z.device)
    labels = torch.cat([labels, labels])  # [0,1,...,N-1,0,1,...,N-1]
    
    # Step 6: 用 cross entropy 计算 loss
    # 对角线上的相似度是正样本的，其他都是负样本的
    loss = F.cross_entropy(sim_matrix, labels)
    
    return loss
```

## 更清晰的图解

```
假设 N=4，batch 里有 4 张图像，8 个增强样本

z = [z1_i, z2_i, z3_i, z4_i, z1_j, z2_j, z3_j, z4_j]
    └────── view1 ──────┘     └────── view2 ──────┘

sim_matrix (8x8):
                    z1_i z2_i z3_i z4_i z1_j z2_j z3_j z4_j
              z1_i [  1   .   .   .   ✓   .   .   .  ]   ← ✓ 是正样本
              z2_i [  .   1   .   .   .   ✓   .   .  ]
              z3_i [  .   .   1   .   .   .   ✓   .  ]
              z4_i [  .   .   .   1   .   .   .   ✓  ]
              z1_j [  ✓   .   .   .   1   .   .   .  ]   ← ✓ 是正样本
              z2_j [  .   ✓   .   .   .   1   .   .  ]
              z3_j [  .   .   ✓   .   .   .   1   .  ]
              z4_j [  .   .   .   ✓   .   .   .   1  ]
              
labels = [0, 1, 2, 3, 0, 1, 2, 3]
         对第0行，label=0，正样本在 sim[0, 4]
         对第1行，label=1，正样本在 sim[1, 5]
         ...
         对第4行，label=0，正样本在 sim[4, 0]
         对第5行，label=1，正样本在 sim[5, 1]
```

## 关键点说明

| 步骤 | 说明 |
|------|------|
| L2 归一化 | 确保 cosine similarity 计算正确，模长不影响相似度 |
| temperature | 越小，相似度分布越 sharp，loss 越关注 hard 负样本 |
| cross entropy | `F.cross_entropy(logits, labels)` 自动做 softmax + log + nll |

## 验证实现的简单测试

```python
# 测试 loss 计算是否正确
z_i = F.normalize(torch.randn(4, 128), p=2, dim=1)
z_j = F.normalize(torch.randn(4, 128), p=2, dim=1)

loss = nt_xent_loss(z_i, z_j, temperature=0.5)
print(f"Loss: {loss.item():.4f}")  # 应该是一个正数

# 验证正样本对之间的相似度应该较高
z = torch.cat([z_i, z_j], dim=0)
sim = torch.matmul(z, z.T)
print(f"正样本对相似度 (应对角线两侧): {sim[0, 4]:.4f}, {sim[4, 0]:.4f}")
```

---

## Q5: 训练流程

**A:**

## 训练流程概览

```
for epoch in range(epochs):
    for batch in dataloader:
        # 1. 取图像
        images, _ = batch  # labels 不要用（无监督）
        
        # 2. 对每张图生成两个增强视图
        view1, view2 = [], []
        for img in images:
            v1, v2 = transform(img)
            view1.append(v1)
            view2.append(v2)
        view1 = torch.stack(view1)
        view2 = torch.stack(view2)
        
        # 3. Encoder + Projection
        h_i = encoder(view1)
        h_j = encoder(view2)
        z_i = projection_head(h_i)
        z_j = projection_head(h_j)
        
        # 4. 计算 NT-Xent Loss
        loss = nt_xent_loss(z_i, z_j, temperature=0.5)
        
        # 5. 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## 完整训练代码

```python
import torch
from tqdm import tqdm

def train_simclr(encoder, projection_head, train_loader, 
                 optimizer, device, epochs=10, temperature=0.5,
                 checkpoint_dir='../checkpoints'):
    """
    SimCLR 自监督预训练
    """
    encoder = encoder.to(device)
    projection_head = projection_head.to(device)
    
    history = {'loss': []}
    
    for epoch in range(epochs):
        encoder.train()
        projection_head.train()
        
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for batch_idx, (images, _) in enumerate(pbar):
            # images: [B, 3, 32, 32]
            images = images.to(device)
            
            # ===== 生成两个增强视图 =====
            view1_list = []
            view2_list = []
            for img in images:
                v1, v2 = transform(img)  # transform 在外部定义
                view1_list.append(v1)
                view2_list.append(v2)
            
            view1 = torch.stack(view1_list).to(device)
            view2 = torch.stack(view2_list).to(device)
            
            # ===== 前向传播 =====
            h_i = encoder(view1)
            h_j = encoder(view2)
            z_i = projection_head(h_i)
            z_j = projection_head(h_j)
            
            # ===== 计算 Loss =====
            loss = nt_xent_loss(z_i, z_j, temperature)
            
            # ===== 反向传播 =====
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # ===== 记录 =====
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        history['loss'].append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Avg Loss: {avg_loss:.4f}")
        
        # ===== 保存 checkpoint =====
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            torch.save({
                'epoch': epoch + 1,
                'encoder_state_dict': encoder.state_dict(),
                'projection_head_state_dict': projection_head.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, f'{checkpoint_dir}/simclr_epoch_{epoch+1}.pth')
    
    return history
```

## 调用方式

```python
# ===== 准备模型 =====
encoder = CNNEncoder(feature_dim=128)
projection_head = ProjectionHead(feature_dim=128, hidden_dim=512, output_dim=128)

# ===== 准备优化器 =====
optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(projection_head.parameters()),
    lr=1e-3
)

# ===== 训练 =====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
history = train_simclr(
    encoder=encoder,
    projection_head=projection_head,
    train_loader=train_loader,
    optimizer=optimizer,
    device=device,
    epochs=10,
    temperature=0.5
)
```

## DataLoader 的设置

```python
from torch.utils.data import Dataset, DataLoader

class TwoViewCIFAR10(Dataset):
    def __init__(self, root, train=True, transform=None, download=True):
        self.cifar10 = CIFAR10(root=root, train=train, 
                               download=download, transform=None)
        self.transform = transform
    
    def __getitem__(self, idx):
        img, _ = self.cifar10[idx]  # 忽略原始 labels
        if self.transform:
            view1, view2 = self.transform(img)
        return (view1, view2), 0  # 返回 0 只是为了兼容 DataLoader
    
    def __len__(self):
        return len(self.cifar10)

# 创建数据集
train_dataset = TwoViewCIFAR10(
    root='../data',
    train=True,
    transform=SimCLRTransform()
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0  # Windows 建议设为 0
)
```

## 关键注意事项

| 问题 | 说明 |
|------|------|
| `num_workers=0` | Windows 多线程有问题，建议设为 0 |
| 不要用 labels | 预训练阶段完全无监督，labels 只在 linear probe 用 |
| `model.train()` | 训练时开启 dropout 和 batch norm |
| `transform` 每次调用都随机 | 同一张图两次调用返回不同的增强结果 |

---

## Q6: Linear Probe 怎么训练？

**A:**

## Linear Probe 核心思想

预训练完成后，丢弃 projection head，冻结 encoder，只训练一个线性分类器。

```
预训练阶段：
Image → Encoder → Projection Head → NT-Xent Loss (训练整个网络)

Linear Probe 阶段：
Image → Encoder(frozen) → Linear Classifier → Cross Entropy Loss (只训练 Linear Classifier)
```

## LinearProbe 模型定义

```python
class LinearProbe(nn.Module):
    def __init__(self, encoder, num_classes=10):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(encoder.fc.out_features, num_classes)
        
        # 冻结 encoder 的所有参数
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def forward(self, x):
        # 使用 no_grad 禁用梯度计算
        with torch.no_grad():
            h = self.encoder(x)  # 提取特征
        return self.classifier(h)  # 线性分类
```

## 训练函数

```python
def train_linear_probe(probe, train_loader, test_loader, 
                       optimizer, device, epochs=10,
                       checkpoint_dir='../checkpoints'):
    """
    Linear Probe 训练
    """
    probe = probe.to(device)
    
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    
    for epoch in range(epochs):
        # ===== 训练阶段 =====
        probe.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
            images = images.to(device)
            labels = labels.to(device)
            
            # 前向传播
            outputs = probe(images)  # [B, 10]
            loss = F.cross_entropy(outputs, labels)
            
            # 反向传播（只更新 classifier）
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 记录
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = 100.0 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # ===== 测试阶段 =====
        probe.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = probe(images)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
        
        test_acc = 100.0 * test_correct / test_total
        
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Test Acc: {test_acc:.2f}%")
        
        # ===== 保存最佳模型 =====
        if test_acc > max(history['test_acc'], default=0):
            torch.save({
                'epoch': epoch + 1,
                'probe_state_dict': probe.state_dict(),
                'test_acc': test_acc,
            }, f'{checkpoint_dir}/linear_probe_best.pth')
    
    return history
```

## 调用方式

```python
import torch.optim as optim

# ===== 加载预训练的 encoder =====
encoder = CNNEncoder(feature_dim=128)

checkpoint = torch.load('../checkpoints/simclr_epoch_10.pth')
encoder.load_state_dict(checkpoint['encoder_state_dict'])

# ===== 创建 Linear Probe =====
probe = LinearProbe(encoder=encoder, num_classes=10)

# ===== 准备数据（Linear Probe 用有标签的数据）=====
from torchvision import transforms

probe_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

train_dataset = CIFAR10(root='../data', train=True, 
                        transform=probe_transform, download=True)
test_dataset = CIFAR10(root='../data', train=False, 
                       transform=probe_transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# ===== 优化器（只优化 classifier）=====
optimizer = optim.Adam(probe.classifier.parameters(), lr=1e-3)

# ===== 训练 =====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
history = train_linear_probe(
    probe=probe,
    train_loader=train_loader,
    test_loader=test_loader,
    optimizer=optimizer,
    device=device,
    epochs=10
)
```

## Linear Probe vs 预训练的区别

| 对比项 | SimCLR 预训练 | Linear Probe |
|--------|--------------|--------------|
| 训练数据 | 无标签图像 | 有标签图像 |
| 训练目标 | 对比学习 | 分类任务 |
| 更新参数 | Encoder + Projection Head | 只更新 Linear Classifier |
| Encoder 参数 | 冻结 | 冻结 |
| Loss | NT-Xent Loss | Cross Entropy Loss |

## 快速验证（只测试不训练）

```python
# 加载预训练模型
encoder = CNNEncoder(feature_dim=128)
checkpoint = torch.load('../checkpoints/simclr_epoch_10.pth')
encoder.load_state_dict(checkpoint['encoder_state_dict'])

probe = LinearProbe(encoder=encoder, num_classes=10)
probe.eval()

# 在测试集上评估
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = probe(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

print(f"Test Accuracy: {100.0 * correct / total:.2f}%")
print(f"Random Baseline: 10%")
```

---

## Q7: 测试结果可视化、预测样例展示？

**A:**

## 1. 展示预测样例

```python
import matplotlib.pyplot as plt
import numpy as np

# CIFAR-10 类别名称
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

def visualize_predictions(probe, test_dataset, device, num_samples=10):
    """
    展示测试图像的真实标签和预测标签
    """
    probe.eval()
    
    # 随机选择样本
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    correct_count = 0
    
    for i, idx in enumerate(indices):
        img, true_label = test_dataset[idx]
        
        # 预测
        with torch.no_grad():
            img_batch = img.unsqueeze(0).to(device)
            output = probe(img_batch)
            pred_label = output.argmax(1).item()
        
        # 反标准化用于显示
        img_display = img.permute(1, 2, 0).numpy()
        img_display = img_display * std + mean
        img_display = np.clip(img_display, 0, 1)
        
        # 显示
        axes[i].imshow(img_display)
        color = 'green' if pred_label == true_label else 'red'
        title = f'True: {CIFAR10_CLASSES[true_label]}\nPred: {CIFAR10_CLASSES[pred_label]}'
        axes[i].set_title(title, color=color, fontsize=10)
        axes[i].axis('off')
        
        if pred_label == true_label:
            correct_count += 1
    
    plt.suptitle(f'Prediction Examples (Accuracy: {correct_count}/{num_samples})', fontsize=14)
    plt.tight_layout()
    plt.savefig('../report/figures/prediction_examples.png', dpi=150)
    plt.show()
    
    return correct_count

# 使用
visualize_predictions(probe, test_dataset, device, num_samples=10)
```

## 2. 绘制 Loss 曲线

```python
def plot_training_loss(history, save_path='../report/figures/loss_curve.png'):
    """
    绘制 contrastive loss 曲线
    """
    plt.figure(figsize=(8, 5))
    plt.plot(history['loss'], marker='o', label='Contrastive Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('SimCLR Pre-training Loss')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()

# 使用
plot_training_loss(history)
```

## 3. 绘制 Linear Probe 训练曲线

```python
def plot_linear_probe_history(history, save_path='../report/figures/linear_probe_curve.png'):
    """
    绘制 Linear Probe 的训练曲线
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss 曲线
    ax1.plot(epochs, history['train_loss'], marker='o', label='Train Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Linear Probe Loss')
    ax1.grid(True)
    ax1.legend()
    
    # Accuracy 曲线
    ax2.plot(epochs, history['train_acc'], marker='o', label='Train Acc')
    ax2.plot(epochs, history['test_acc'], marker='s', label='Test Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Linear Probe Accuracy')
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()

# 使用
plot_linear_probe_history(history)
```

## 4. 生成实验报告结果汇总

```python
def print_results_summary(train_images, pretrain_epochs, probe_epochs, 
                          test_accuracy, history):
    """
    打印结果摘要，用于填报告
    """
    print("=" * 50)
    print("实验结果摘要")
    print("=" * 50)
    print(f"预训练图像数: {train_images}")
    print(f"预训练 Epoch: {pretrain_epochs}")
    print(f"Linear Probe Epoch: {probe_epochs}")
    print(f"测试准确率: {test_accuracy:.2f}%")
    print(f"随机猜测基准: 10%")
    print(f"高于基准: {test_accuracy - 10:.2f}%")
    print("=" * 50)
    
    print("\n预训练 Loss 变化:")
    for epoch, loss in enumerate(history['loss'], 1):
        print(f"  Epoch {epoch}: {loss:.4f}")
    
    final_loss = history['loss'][-1]
    initial_loss = history['loss'][0]
    print(f"\nLoss 下降: {initial_loss:.4f} → {final_loss:.4f} ({(initial_loss - final_loss) / initial_loss * 100:.1f}%)")

# 使用
print_results_summary(
    train_images=5000,
    pretrain_epochs=10,
    probe_epochs=10,
    test_accuracy=45.3,
    history=pretrain_history
)
```

## 5. 完整测试脚本示例

```python
# code/test_predictions.py

import torch
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ===== 配置 =====
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_PATH = '../checkpoints/linear_probe_best.pth'
NUM_SAMPLES = 10

# ===== 加载模型 =====
encoder = CNNEncoder(feature_dim=128)
probe = LinearProbe(encoder=encoder, num_classes=10)

checkpoint = torch.load(CHECKPOINT_PATH)
probe.load_state_dict(checkpoint['probe_state_dict'])
probe = probe.to(DEVICE)
probe.eval()

# ===== 加载测试数据 =====
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

test_dataset = CIFAR10(root='../data', train=False, 
                       transform=test_transform, download=True)

# ===== 展示预测结果 =====
print("展示预测样例...")
visualize_predictions(probe, test_dataset, DEVICE, num_samples=NUM_SAMPLES)
print("图像已保存到 report/figures/prediction_examples.png")

# ===== 计算整体准确率 =====
print("\n计算整体测试集准确率...")
correct = 0
total = 0

test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = probe(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

accuracy = 100.0 * correct / total
print(f"测试集准确率: {accuracy:.2f}%")
print(f"随机基准: 10%")
print(f"高于随机基准: {accuracy - 10:.2f}%")
```

## 生成的图片汇总

| 图片 | 文件名 | 内容 |
|------|--------|------|
| 增强效果 | `augmentation_demo.png` | 原始图 + View1 + View2 对比 |
| Loss 曲线 | `loss_curve.png` | SimCLR 预训练的 loss 下降曲线 |
| Linear Probe | `linear_probe_curve.png` | 训练 loss 和 accuracy 曲线 |
| 预测样例 | `prediction_examples.png` | 10 张测试图的真实/预测标签 |

---

## 完整项目文件结构

```
mini-simclr-assignment-main/
├── code/
│   ├── data/
│   │   └── augmentations.py      # 数据增强
│   ├── models/
│   │   ├── encoder.py            # CNN Encoder
│   │   └── projection_head.py    # Projection Head
│   ├── losses/
│   │   └── nt_xent.py            # NT-Xent Loss
│   ├── train/
│   │   └── simclr_pretrain.py    # SimCLR 预训练
│   ├── linear_probe/
│   │   └── linear_probe.py       # Linear Probe
│   ├── utils/
│   │   └── visualization.py      # 可视化工具
│   └── main.py                   # 主入口
├── report/
│   ├── figures/
│   │   ├── augmentation_demo.png
│   │   ├── loss_curve.png
│   │   ├── linear_probe_curve.png
│   │   └── prediction_examples.png
│   └── ai.md                     # AI 问答记录
├── checkpoints/                  # 模型 checkpoints
├── data/                         # CIFAR-10 数据集
├── logs/                         # 训练日志
├── results/                      # 最终结果
└── report-template.md            # 报告模板
```

---

## 对话摘要

本次对话覆盖了 SimCLR 论文复现的完整流程，包括：

1. **数据集下载** - 使用 torchvision.datasets.CIFAR10 自动下载
2. **数据增强** - 实现 4 种增强：RandomResizedCrop, RandomHorizontalFlip, ColorJitter, RandomGrayscale
3. **模型结构** - CNN Encoder + Projection Head
4. **NT-Xent Loss** - 详细讲解了 loss 的计算方式和实现步骤
5. **预训练流程** - SimCLR 自监督预训练的完整代码
6. **Linear Probe** - 冻结 encoder，训练线性分类器
7. **可视化** - 预测样例展示、训练曲线绘制

所有代码均为 Windows 兼容版本，`num_workers=0` 避免多线程问题。