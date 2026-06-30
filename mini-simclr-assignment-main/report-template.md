# Mini-SimCLR 图像表征学习复现实验报告

## 1. 论文信息

- 论文名称：A Simple Framework for Contrastive Learning of Visual Representations
- 论文地址：https://arxiv.org/abs/2002.05709
- 官方代码参考：https://github.com/google-research/simclr

## 2. 任务说明

本实验复现的任务是自监督图像表征学习。

```text
预训练输入：无标签图像
预训练目标：让同一图像的两种增强视图在表征空间中更接近，让不同图像的表征更远
评估方式：冻结 encoder，训练 linear probe，报告 CIFAR-10 分类准确率
```

## 3. 数据集

- 数据集名称：CIFAR-10
- 数据集地址：https://www.cs.toronto.edu/~kriz/cifar.html
- 实际使用预训练图像数：2000
- 实际使用 linear probe 训练图像数：2000
- 实际使用测试图像数：1000
- 使用设备：CPU / GPU
- 总训练耗时：20min

## 4. 数据增强

请说明自己使用的增强策略：

| 增强方法 | 参数设置 |
|---|---|
| RandomResizedCrop |  |
| RandomHorizontalFlip |  |
| ColorJitter |  |
| RandomGrayscale |  |
| GaussianBlur |  |

请说明为什么这些增强适合 SimCLR：

```text
RandomResizedCrop随机裁剪
RandomHorizontalFlip随机水平翻转
ColorJitter颜色抖动
RandomGrayscale随机灰度化

原因：
随机裁剪迫使学习局部语义，不是全局颜色
随机翻转后语义不变，学习形状不变性
颜色抖动防止依赖颜色，学习结构特征
随即灰度化去除颜色，强迫从形状识别
共同目标：学到语义相似性，而非表面相似性。
```

## 5. 模型结构

请说明自己的 Mini-SimCLR 结构：

```text
Image -> Two Augmented Views -> Shared CNN Encoder -> Projection Head -> NT-Xent Loss
```

### 5.1 Encoder

- encoder 类型：小型 CNN
- 输出特征维度：256维
- 是否使用预训练权重：否

### 5.2 Projection Head

- MLP 层数：2层
- hidden dimension：512
- output dimension：128
- 是否使用 ReLU / BatchNorm：使用了ReLU

### 5.3 Linear Probe

- encoder 是否冻结：是
- linear classifier 输入维度：256维
- 类别数：10

## 6. Loss 实现

请说明 NT-Xent loss 的实现方式：
def nt_xent_loss(z1, z2, temperature=0.5):
    N = z1.shape[0]  # batch size = 64
    
    # 1. 拼接两个视图
    z = torch.cat([z1, z2], dim=0)  # (2N, 128) = (128, 128)
    z = F.normalize(z, dim=1)       # L2 归一化
    
    # 2. 计算 pairwise cosine similarity
    similarity = torch.mm(z, z.t())  # (2N, 2N) = (128, 128)
    similarity = torch.clamp(similarity, -1.0, 1.0)
    
    # 3. 用 temperature 缩放
    sim = similarity / temperature  # (128, 128)
    
    # 4. 掩码：对角线自身对自身，排除
    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, float('-inf'))
    
    # 5. 正样本：view1[i] 的正样本是 view2[i]（索引 i+N）
    #           view2[i] 的正样本是 view1[i]（索引 i）
    labels = torch.arange(N, device=z.device)  # 0,1,2,...,63
    
    # view1 的正样本在 sim[:N, N:]（第 i 行第 i+N 列）
    # view2 的正样本在 sim[N:, :N]（第 i+N 行第 i 列）
    loss = F.cross_entropy(sim[:N, N:], labels) + \
           F.cross_entropy(sim[N:, :N], labels)
    
    return loss / 2

- batch size：64
- `2N` 个增强样本如何构造：view1 和 view2 拼接，共 128 个样本
- 正样本索引如何确定：sim[i, i+N] 和 sim[i+N, i]
- temperature：0.5
- logits shape：(128, 128)

可以粘贴关键代码片段或伪代码。

## 7. 训练设置

### 7.1 自监督预训练

| 配置 | 数值 |
|---|---:|
| train images | 2000 |
| epochs | 10 |
| batch size | 64 |
| optimizer | Adam |
| learning rate | 1e-3 |
| temperature |0.5 |
| encoder | 小型 CNN |
| device | CPU |

### 7.2 Linear Probe

| 配置 | 数值 |
|---|---:|
| train images | 2000 |
| test images | 1000 |
| epochs | 6 |
| batch size | 64 |
| optimizer | Adam |
| learning rate |  1e-3 |
| device | CPU  |

## 8. 训练过程

粘贴 contrastive loss 日志或 loss 曲线。

示例：

| Epoch | Contrastive Loss |
|---|---:|
| 1 | Epoch 1/10, Average Loss: 3.4472 |
| 2 | Epoch 2/10, Average Loss: 3.1011 |
| 3 | Epoch 3/10, Average Loss: 2.9979 |
| 4 | Epoch 4/10, Average Loss: 2.8893 |
| 5 | Epoch 5/10, Average Loss: 2.8289 |
| 6 | Epoch 6/10, Average Loss: 2.7687 |
| 7 | Epoch 7/10, Average Loss: 2.7496 |
| 8 | Epoch 8/10, Average Loss: 2.7356 |
| 9 | Epoch 9/10, Average Loss: 2.7112 |
| 10 | Epoch 10/10, Average Loss: 2.6858 |

请简要描述 loss 是否下降，以及训练是否稳定：

```text
Loss 下降：从 3.45 下降到 2.69，呈平稳下降趋势
训练稳定性：稳定，每个 epoch 的 loss 都在下降，没有剧烈波动
```

## 9. Linear Probe 结果

| 指标 | 结果 |
|---|---:|
| test accuracy | 36.40% |
| random baseline | 10% |

请分析结果是否明显高于随机猜测：

```text
是的，结果明显高于随机猜测
```

## 10. 预测结果展示

至少展示 3 个测试样例。

| 图片编号 | 真实类别 | 预测类别 | 是否正确 |
|---|---|---|---|
| 1 | cat | frog | 错误 |
| 2 | ship | ship | 正确 |
| 3 | ship | ship | 正确 |
| 4 | airplane | ship | 错误 |
| 5 | frog | frog | 正确 |

## 11. 问题与改进

请简要说明：

- 遇到了哪些问题；
- 最终如何解决；
- 如果继续改进，可以从哪些方面入手，例如 batch size、epoch、temperature、projection head、数据增强等。

```text
识别准确率不高，最后增加了训练轮次。继续改进：可以通过增加预训练数据量到5000张、延长训练epochs、使用表达能力更强的ResNet-18替代小型CNN等方法来提高Linear Probe准确率
```

## 12. AI 对话过程记录

- 录制工具：
- 对话链接：
- 使用的 AI 模型：
- 累计对话时长 / 会话数：

简要说明 AI 在哪些环节提供帮助，以及哪些部分是自己独立完成或验证的：

```text
（在这里填写）
```

## 13. Git 提交记录

- 仓库地址：
- 总 commit 数：

粘贴 `git log --oneline` 输出：

```text
（在这里粘贴 git log --oneline）
```
