import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader
import timm
from medmnist import BloodMNIST
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# ================= 配置 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 类别名称（要和你的 app.py 里保持一致）
CLASS_NAMES = [
    "basophil", "eosinophil", "erythroblast", 
    "immature granulocyte", "lymphocyte", 
    "monocyte", "neutrophil", "platelet"
]

# 解决 Matplotlib 中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 用黑体
plt.rcParams['axes.unicode_minus'] = False

# 数据预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def evaluate():
    print("正在加载测试集...")
    test_dataset = BloodMNIST(split='test', transform=transform, download=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    print("正在加载模型...")
    model = timm.create_model('resnet18', pretrained=False, num_classes=8)
    model.load_state_dict(torch.load("blood_cell_model.pth", map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    y_true = []
    y_pred = []

    print("开始进行测试集推理...")
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(DEVICE)
            targets = targets.squeeze().long()
            
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            y_true.extend(targets.numpy())
            y_pred.extend(predicted.cpu().numpy())

    # 1. 打印分类报告 (Classification Report)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("\n================ 详细分类报告 ================\n")
    print(report)
    
    # 将报告保存为 txt 文件
    with open("classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("✅ 分类报告已保存为 classification_report.txt")

    # 2. 绘制混淆矩阵 (Confusion Matrix)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('BloodMNIST Confusion Matrix', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # 调整布局并保存图片
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    print("✅ 混淆矩阵已保存为 confusion_matrix.png")
    plt.show()

if __name__ == "__main__":
    evaluate()