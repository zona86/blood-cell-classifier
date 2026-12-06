# 🩸 血细胞智能识别系统 (Blood Cell Classifier)

> 《人工智能导论》课程大作业：基于 ResNet18 与 FastAPI 的血细胞图像分类应用开发实践。

本项目基于 PyTorch 深度学习框架，使用预训练的 **ResNet18** 模型对 **BloodMNIST** 数据集进行迁移学习微调，并使用 **FastAPI** 搭建了轻量级 Web 服务。项目包含从数据处理、模型训练、API 接口封装到可视化前端交互的完整闭环，支持局域网及通过内网穿透技术进行跨设备访问。

## ✨ 项目亮点

- **标准数据集**：使用 MedMNIST 提供的 BloodMNIST 血液细胞数据集（8分类，包含嗜碱性粒细胞、嗜酸性粒细胞、淋巴细胞等）。
- **迁移学习**：基于 `timm` 库加载 ResNet18 预训练权重，利用少量训练数据即可快速收敛。
- **可视化前端**：内置美观、现代的 HTML 界面，支持拖拽上传图片，并展示模型预测的 Top-3 概率分布及细胞医学小百科。
- **RESTful API**：提供轻量级的 FastAPI 接口，支持跨平台、跨语言调用模型服务。

## 📂 文件结构

    blood-cell-classifier/
    ├── train.py              # 模型训练脚本（包含数据下载、预处理、训练与评估）
    ├── app.py                # FastAPI 后端服务（加载模型并对外提供预测接口）
    ├── index.html            # 前端可视化交互页面
    ├── requirements.txt      # 项目所需依赖库列表
    ├── README.md             # 项目说明文档
    └── blood_cell_model.pth  # 训练好的模型权重文件（运行 train.py 后生成）

## 🚀 快速开始 (本地复现指南)

### 1. 环境准备
建议新建一个 Conda 环境，避免依赖冲突：
    conda create -n cnn_lab python=3.10 -y
    conda activate cnn_lab
根据你的电脑是否有 NVIDIA 显卡，安装对应的 PyTorch (此处以 CPU 版本为例，GPU 版请参考 PyTorch 官网)：
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
安装其余依赖库：
    pip install -r requirements.txt

### 2. 模型训练
运行训练脚本，脚本会自动下载 BloodMNIST 数据集并开始训练：
    python train.py
> **注意**：首次运行会自动下载约 100MB 的数据集和 ResNet18 预训练权重。如果权重下载较慢，请在 `train.py` 开头添加 `import os; os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"` 以使用国内镜像。
> 训练完成后，当前目录下会生成 `blood_cell_model.pth` 权重文件。

### 3. 启动 Web 服务
运行后端脚本：
    python app.py
看到 `Uvicorn running on http://0.0.0.0:8000` 即表示启动成功。

### 4. 网页体验
打开浏览器，访问 `http://127.0.0.1:8000` 即可打开可视化界面，上传任意一张血细胞图片即可进行实时识别。

## 🔬 技术细节

- **框架**：PyTorch, timm, FastAPI, Uvicorn
- **数据集**：MedMNIST (BloodMNIST), 包含 8 个类别的血液细胞图像
- **输入尺寸**：原图 28x28，预处理上采样至 224x224 (适配 ResNet18)
- **评估指标**：准确率 (Accuracy)

## 📝 免责声明
本项目为学术课程作业演示用途，模型预测结果仅供参考，**不能替代专业医生的临床病理诊断**。

---


