from ultralytics import YOLO
from pathlib import Path

cwd = Path.cwd()
# ------------YOLOv8x-----------------  # 使用预训练模型（YOLOv8x
model_weights = cwd / "yolo_cls" / "yolov8x.pt"
model = YOLO(model=model_weights)
# ------------MIF-YOLOv8x-------------
# model = YOLO(model="yolov8x.yaml")      # 一般使用模型配置文件
model = YOLO(model="mif-yolov8x.yaml")      # 一般使用模型配置文件
# -------------中断继续训练-------------
# model = YOLO(model="/home/codes/DeepLearning/YOLOv8/runs/detect/train60/weights/last.pt")


# 开始训练
results = model.train(
    data="/home/codes/DeepLearning/YOLOv8/data/20250108data/config.yaml", 
    epochs=500,
    batch=16,           # 增加batchsize，可提高推理时间
    imgsz=640,
    workers=16,
    device=[1],
    # resume=True,   # 恢复训练 （解决训练时默认一个文件夹）
    project='/home/codes/DeepLearning/YOLOv8/runs/detect'  # 添加 指定保存路径
    
)


