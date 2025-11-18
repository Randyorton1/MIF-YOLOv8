from ultralytics import YOLO


# # Load a model
# model = YOLO("yolo11n.pt")  # load an official model
model = YOLO("runs/detect/train62/weights/best.pt")  # load a custom model
# model.half()  # 将模型权重转换为半精度浮点数
# Validate the model   默认使用config.yaml中的val数据集进行验证
metrics = model.val(data="data/20250108data/config.yaml",
                    project='runs/detect',
                    device=[1],
                    # conf=0.001,   # 默认0.001
                    # iou=0.8,
                    # split='test'
                    )  # no arguments needed, dataset and settings remembered 

