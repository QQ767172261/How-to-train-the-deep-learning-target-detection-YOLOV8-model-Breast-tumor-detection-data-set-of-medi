| **项目** | **详情** |
| :--- | :--- |
| **数据集名称** | 乳腺肿瘤检测数据集 |
| **图像总数** | 4,279 张 |
| **训练集数量** | 3,423 张 |
| **验证集数量** | 856 张 |
| **类别数量** | 1 类 |
| **类别名称** | tumor |
| **包含 tumor 的图像数量** | 4,278 张 |
| **tumor 标注框总数** | 5,468 个 |
| **数据划分比例** | 训练集 : 验证集 = 8 : 2 |
| **标注格式** | YOLO 格式（.txt） |
| **适用模型** | YOLOv5, YOLOv7, YOLOv8 等 |
| **任务类型** | 医学图像目标检测 |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cf2592d9eebc43afa05d7fcbc5e25381.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2a422044b12e47268d3934bde5000877.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/33fcade196c742b4ae4f79514ed686c7.png)
1















![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/936565545db842f69f88ccbc9fa1c8b0.png)
**乳腺肿瘤检测YOLO数据集** 的 **详细 YOLOv8 训练代码**，基于 [Ultralytics](https://github.com/ultralytics/ultralytics) 框架，支持直接训练、验证、推理和模型导出。

---

## ✅ 一、环境安装

```bash
# 安装或升级 Ultralytics
pip install ultralytics
# 或
pip install --upgrade ultralytics
```

> 官方文档：[https://docs.ultralytics.com](https://docs.ultralytics.com)

---

## ✅ 二、数据集目录结构

同学，请确保数据集按以下结构组织：

```
breast_tumor_dataset/
├── images/
│   ├── train/      # 3423 张训练图像
│   └── val/        # 856 张验证图像
├── labels/
│   ├── train/      # 对应的 YOLO .txt 标注文件
│   └── val/
└── data.yaml       # 数据集配置文件
```

---

## ✅ 三、创建 `data.yaml` 文件

在 `breast_tumor_dataset/` 目录下创建 `data.yaml`：

```yaml
# data.yaml

nc: 1
names: ['tumor']

train: ./breast_tumor_dataset/images/train
val: ./breast_tumor_dataset/images/val
```

---

## ✅ 四、完整训练代码（Python 脚本）

```python
from ultralytics import YOLO

# 1. 加载预训练模型（推荐使用轻量或中等模型，防止过拟合）
model = YOLO('yolov8s.pt')  # 可替换为 yolov8n.pt, yolov8m.pt

# 2. 开始训练
print("🚀 开始训练乳腺肿瘤检测模型...")

results = model.train(
    data='breast_tumor_dataset/data.yaml',  # 数据集配置文件
    epochs=100,                             # 训练轮数
    imgsz=640,                              # 输入图像大小（可尝试 512 或 768）
    batch=16,                               # 批次大小（根据 GPU 显存调整）
    device=0,                               # 使用 GPU 0，CPU 使用 None
    workers=4,                              # 数据加载线程数
    name='breast_tumor_yolov8s',            # 实验名称
    project='runs/train',                   # 结果保存路径
    exist_ok=False,                         # 禁止覆盖同名实验
    optimizer='AdamW',                      # 优化器
    lr0=0.01,                               # 初始学习率
    momentum=0.937,
    weight_decay=0.0005,
    patience=20,                            # 早停耐心值
    amp=True,                               # 混合精度训练
    close_mosaic=10,                        # 最后10轮关闭 Mosaic 增强（提升收敛）
    
    # 数据增强（医学图像需谨慎）
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=5.0,        # 轻微旋转
    translate=0.1,
    scale=0.3,
    flipud=0.0,
    fliplr=0.5,         # 左右翻转（推荐）
    mosaic=1.0,
    mixup=0.1,
)
```

---

## ✅ 五、验证与测试

### 1. 验证模型性能

```python
# 加载最佳模型
model = YOLO('runs/train/breast_tumor_yolov8s/weights/best.pt')

# 在验证集上评估
metrics = model.val()
print(f"mAP@0.5: {metrics.box.map50:.3f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.3f}")
print(f"Precision: {metrics.box.precision:.3f}")
print(f"Recall: {metrics.box.recall:.3f}")
```

---

## ✅ 六、推理示例

### 单图推理

```python
results = model('test_mammogram.jpg', conf=0.3)
results[0].show()
results[0].save(filename='result.jpg')
```

### 批量推理

```python
model.predict(
    source='test_images/',
    save=True,
    project='runs/detect',
    name='tumor_results',
    conf=0.3,
    imgsz=640
)
```

---

## ✅ 七、模型导出（用于部署）

```python
# 导出为 ONNX
model.export(format='onnx', dynamic=True, opset=13)

# 导出为 TensorRT（GPU 高性能）
model.export(format='engine', half=True)

# 导出为 TFLite（移动端）
model.export(format='tflite')

# 导出为 CoreML（iOS）
model.export(format='coreml')
```

---

## ✅ 八、训练结果输出

| 文件/目录 | 说明 |
|---------|------|
| `runs/train/breast_tumor_yolov8s/weights/best.pt` | 最佳模型权重 |
| `runs/train/breast_tumor_yolov8s/weights/last.pt` | 最终模型权重 |
| `results.png` | 训练曲线（loss, mAP 等） |
| `confusion_matrix.png` | 混淆矩阵 |
| `labels/*.jpg` | 标注可视化图 |

---

✅ **总结**：  
该代码可直接用于您的 **乳腺肿瘤检测数据集**，适用于医学影像中的小目标检测任务。训练完成后可用于：
- 辅助医生进行乳腺癌筛查
- 提高诊断效率与一致性
- 构建 AI 辅助诊断系统（CAD）

