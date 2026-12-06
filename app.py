from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse  
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torch
from torchvision import transforms
import timm
import io

# ================= 配置 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# BloodMNIST 的 8 个类别名称
CELL_INFO = {
    0: {"name": "嗜碱性粒细胞 (basophil)", "desc": "数量最少。主要参与过敏反应，能释放组胺，引起血管扩张。"},
    1: {"name": "嗜酸性粒细胞 (eosinophil)", "desc": "具有吞噬能力。主要参与对抗寄生虫感染，以及调节过敏反应。"},
    2: {"name": "有核红细胞 (erythroblast)", "desc": "未成熟的红细胞。正常外周血中不应出现，若出现通常提示骨髓造血异常。"},
    3: {"name": "未成熟粒细胞 (immature granulocyte)", "desc": "骨髓中尚未完全成熟的粒细胞。外周血增多常见于严重感染或白血病。"},
    4: {"name": "淋巴细胞 (lymphocyte)", "desc": "免疫系统的核心力量。包括T细胞和B细胞，负责识别和消灭病原体。"},
    5: {"name": "单核细胞 (monocyte)", "desc": "体积最大的白细胞。可分化为巨噬细胞，负责吞噬病原体和清理死亡细胞。"},
    6: {"name": "中性粒细胞 (neutrophil)", "desc": "白细胞中数量最多。急性细菌感染时，其数量会迅速增加，是抗感染的急先锋。"},
    7: {"name": "血小板 (platelet)", "desc": "并非完整的细胞。主要负责血管破损时的凝血和止血过程。"}
}

# 预处理（必须与训练时完全一致）
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 初始化应用
app = FastAPI(title="血细胞分类 API")

@app.get("/")
async def read_index():
    return FileResponse("index.html")

# 加载模型
print("正在加载模型...")
model = timm.create_model('resnet18', pretrained=False, num_classes=8)
model.load_state_dict(torch.load("blood_cell_model.pth", map_location=DEVICE))
model = model.to(DEVICE)
model.eval()
print("✅ 模型加载成功！")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
    conf, pred_idx = torch.max(probabilities, 0)
    pred_idx_int = pred_idx.item()
    
    # 解析所有类别的概率
    all_probs = {CELL_INFO[i]["name"]: float(probabilities[i].item()) for i in range(8)}
    
    return {
        "预测类别": CELL_INFO[pred_idx_int]["name"],
        "置信度": f"{conf.item() * 100:.2f}%",
        "置信度数值": conf.item(),  # 传给前端做判断
        "细胞简介": CELL_INFO[pred_idx_int]["desc"],  # 新增：医学百科
        "所有类别概率": all_probs
    }

if __name__ == "__main__":
    import uvicorn
    # 启动服务
    uvicorn.run(app, host="0.0.0.0", port=8000)
