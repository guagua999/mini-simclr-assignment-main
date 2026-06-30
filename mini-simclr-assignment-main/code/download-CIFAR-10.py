# download_cifar10.py
import torchvision
import torchvision.transforms as transforms

# 下载 CIFAR-10
print("正在下载 CIFAR-10 数据集...")
train_dataset = torchvision.datasets.CIFAR10(
    root=r"C:\\Users\\16011\\Desktop\\mini-simclr-assignment-main\\mini-simclr-assignment-main\\data",
    train=True,
    download=True
)

test_dataset = torchvision.datasets.CIFAR10(
    root=r"C:\\Users\\16011\\Desktop\\mini-simclr-assignment-main\\mini-simclr-assignment-main\\data",
    train=False,
    download=True
)

print(f"\n训练集: {len(train_dataset)} 张图片")
print(f"测试集: {len(test_dataset)} 张图片")
print(f"图片尺寸: {train_dataset[0][0].size}")
print(f"类别: {train_dataset.classes}")