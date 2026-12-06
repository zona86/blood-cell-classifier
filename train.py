import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
import timm
from medmnist import BloodMNIST

# ================= 配置 =================
BATCH_SIZE = 64
EPOCHS = 5
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用的设备: {DEVICE}")

# 数据预处理：MedMNIST是28x28，ResNet18预训练需要224x224
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def train():
    print("正在下载/加载 BloodMNIST 数据集...")
    train_dataset = BloodMNIST(split='train', transform=data_transform, download=True)
    val_dataset = BloodMNIST(split='val', transform=data_transform, download=True)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 使用 timm 加载预训练的 ResNet18，输出 8 个类别 (BloodMNIST有8种血细胞)
    model = timm.create_model('resnet18', pretrained=True, num_classes=8)
    model = model.to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, targets in train_loader:
            # MedMNIST 的标签形状为 (B, 1)，需要 squeeze 成 (B,)
            inputs, targets = inputs.to(DEVICE), targets.squeeze().long().to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # 验证阶段
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.squeeze().long().to(DEVICE)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
                
        val_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] 训练损失: {running_loss/len(train_loader):.4f} | 验证集准确率: {val_acc:.2f}%")
    
    # 保存模型权重
    torch.save(model.state_dict(), "blood_cell_model.pth")
    print("✅ 训练完成！模型已保存为 blood_cell_model.pth")

if __name__ == "__main__":
    train()