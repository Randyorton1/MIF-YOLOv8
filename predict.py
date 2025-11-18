from ultralytics import YOLO
from pathlib import Path
import cv2  
import pydicom
import numpy as np

import sys
import os

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(unet_dir)
from unet import Unet
from PIL import Image
import matplotlib.pyplot as plt
# =======================
# 输入：任意尺寸图像
# 1.滑动窗口切片成多个子窗口
# 2.对每个子窗口进行推理，并将检测框坐标转换到原图位置
# 3.集合各子窗口探测结果，非极大值抑制
# 输出：最终检测结果

# =======================

def read_image(img_path):
    img_path = Path(img_path)
    if img_path.suffix.lower() == '.dcm':
        # 读取 DICOM 文件
        dicom = pydicom.dcmread(str(img_path))
        image = dicom.pixel_array
        print("DCMimage.shape: ", image.shape)    
        # DICOM 图像通常是 16 位的，需要转换为 8 位以便于显示和处理
        image = image.astype(float)
        image = (image - image.min()) / (image.max() - image.min())
        image = (image * 255).astype(np.uint8)
        
        # 图像增强：应用自适应直方图均衡化
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8,8))
        image = clahe.apply(image)
        
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)  # 单通道变三通道
        
    else:
        # 使用 OpenCV 读取其他格式的图像
        image = cv2.imread(str(img_path))
    
    if image is None:
        print(f"无法读取图像: {img_path}")
        return None
    return image

def sliding_window(image, window_size, step_size):
    """
    在图像上应用滑动窗口技术。

    参数:
    image: 输入的图像，通常是一个numpy数组。
    window_size: 一个元组 (width, height)，表示滑动窗口的大小。
    step_size: 一个元组 (x_step, y_step)，表示在x和y方向上的步长。

    返回:
    一个生成器，每次迭代返回一个元组 (x, y, window)，其中:
    x, y: 当前窗口左上角在原图中的坐标。
    window: 当前窗口对应的图像切片。

    工作原理:
    1. 外层循环控制y方向的移动，从0开始，到图像高度减去窗口高度为止。
    2. 内层循环控制x方向的移动，从0开始，到图像宽度减去窗口宽度为止。
    3. 每次迭代都会yield一个新的窗口，包含其在原图中的位置和对应的图像数据。
    4. 使用step_size来控制窗口的移动步长，可以实现重叠或不重叠的滑动。
    """
  
    for y in range(0, image.shape[0], step_size[1]):
        if y + window_size[1] > image.shape[0]:
            y = image.shape[0] - window_size[1]
        for x in range(0, image.shape[1] , step_size[0]):
            yield (x, y, image[y:y + window_size[1], x:x + window_size[0]])
            
    # 在滑动窗口函数之后添加以下代码：绘制滑动窗口
    image_with_windows = draw_sliding_windows(image, window_size, step_size)

    # 保存带有滑动窗口的图像
    window_output_path = f'/home/codes/DeepLearning/YOLOv8/image_with_windows/{Path(img_path).stem}_with_windows.jpg'
    cv2.imwrite(window_output_path, image_with_windows)
    print(f"带有滑动窗口的图像已保存至: {window_output_path}")
def draw_sliding_windows(image, window_size, step_size):
    """
    在原图上绘制所有滑动窗口的边界线。

    参数:
    image: 输入的图像
    window_size: 滑动窗口的大小，格式为 (width, height)
    step_size: 滑动步长，格式为 (x_step, y_step)

    返回:
    带有滑动窗口边界线的图像
    """
    image_with_windows = image.copy()
    height, width = image.shape[:2]

    for y in range(0, height - window_size[1] + 1, step_size[1]):
        for x in range(0, width - window_size[0] + 1, step_size[0]):
            # 绘制窗口边界
            cv2.rectangle(image_with_windows, (x, y), (x + window_size[0], y + window_size[1]), (0, 255, 255), 1)

    return image_with_windows

def non_max_suppression(detections):
    """
    非极大值抑制（NMS）函数的实现。
    修改后的算法工作原理如下：
    1. 首先，将所有检测结果按置信度降序排序。
    2. 遍历所有检测框：
       - 如果当前框与任何其他框有交集（无论交集大小），合并这些框。
       - 合并时，取所有相交框中置信度最高的作为合并后的置信度。
       - 合并的边界框包含所有相交框。
    3. 重复步骤2，直到处理完所有检测框。
    4. 对于无交集的检测框，直接保留在最终结果中。
    5. 对于合并后的框，如果与其他框还有交集，继续合并，直到没有交集为止。

    参数:
    detections: 包含所有检测结果的列表，每个元素是一个字典，包含'confidence'、'class'和'bbox'键。
    iou_threshold: 此参数在新算法中不再使用，保留是为了保持函数签名一致。

    返回:
    merged: 经过合并处理后的检测框列表。
    """
    # 按置信度降序排序
    sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    merged = []

    while sorted_detections:
        current = sorted_detections.pop(0)
        to_merge = [current]
        '''
        这段代码引入了一个while True循环,允许在发现交集后继续合并框,直到没有更多的框可以合并为止。
        每次合并后,它会更新current['bbox']为合并后的边界框, 这样可以确保在下一次迭代中考虑到新的合并框。
        这种方法更全面,能够处理多个重叠框的合并,确保所有相关框都被合并到一个最终框中
        '''
        while True:
            has_merged = False
            i = 0
            while i < len(sorted_detections):
                if has_intersection(current['bbox'], sorted_detections[i]['bbox']):
                    print("=============NMS时, 存在交集, 进行合并==========")
                    to_merge.append(sorted_detections.pop(i))
                    has_merged = True
                # #  # 添加对紧挨框的处理
                # elif is_adjacent(current['bbox'], sorted_detections[i]['bbox']):
                #     print("=============NMS时, 存在紧挨框, 进行合并==========")
                #     to_merge.append(sorted_detections.pop(i))
                #     has_merged = True
                else:
                    i += 1
            
            if not has_merged:
                break
            
            # 更新当前框为合并后的框
            current['bbox'] = merge_bboxes([d['bbox'] for d in to_merge])
            
        if len(to_merge) > 1:
            # 合并检测框
            merged_bbox = merge_bboxes([d['bbox'] for d in to_merge])
            merged_confidence = max(d['confidence'] for d in to_merge)
            merged_class = max(to_merge, key=lambda x: x['confidence'])['class']
            
            merged.append({
                'bbox': merged_bbox,
                'confidence': merged_confidence,
                'class': merged_class
            })
        else:
            # 无交集的检测框直接添加到结果中
            merged.append(current)

    return merged

def is_adjacent(box1, box2, threshold=5):
    """
    检查两个边界框是否紧挨, 两个框的左右边缘相同, 就认为它们是紧挨的(暂未考虑垂直方向紧邻)
    由于两个框坐标为浮点数, 紧挨处不会完全一致, 故设置一个很小的阈值threshold=1
    """
    # return (box1[2] >= box2[0] - threshold or box1[0] <= box2[2] + threshold)
    return (box1[2] >= box2[0] - threshold and box1[0] <= box2[2] + threshold) or \
           (box2[2] >= box1[0] - threshold and box2[0] <= box1[2] + threshold)
def has_intersection(box1, box2):
    """检查两个边界框是否有交集"""
    return not (box1[2] < box2[0] or box1[0] > box2[2] or box1[3] < box2[1] or box1[1] > box2[3])

def merge_bboxes(bboxes):
    """合并多个边界框"""
    x1 = min(box[0] for box in bboxes)
    y1 = min(box[1] for box in bboxes)
    x2 = max(box[2] for box in bboxes)
    y2 = max(box[3] for box in bboxes)
    return [x1, y1, x2, y2]




def filter_detections_within_weld(detections, PY1, PY2):
    """
    过滤检测结果，只保留在焊缝区域内的检测框
    """
    filtered = []
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        # 检查检测框是否完全在焊缝区域内
        if y1 >= PY1 and y2 <= PY2:
            filtered.append(det)
        else:
            print(f"过滤掉边界框: ({x1}, {y1}, {x2}, {y2}), 因为超出焊缝区域")
    
    print(f"过滤前检测框数量: {len(detections)}, 过滤后检测框数量: {len(filtered)}")
    return filtered

def segment_weld_area(img_path):
        """
        分割焊缝区域并找到竖直焊缝的左右边界
        
        参数:
        img_path (str): 图像文件的路径
        
        返回:
        tuple: 包含左边界PX1和右边界PX2的元组
        """
        if img_path.lower().endswith('.dcm'):
            # 读取DICOM文件
            dicom = pydicom.dcmread(img_path)
            image_array = dicom.pixel_array
            
            # 将DICOM图像转换为8位灰度图像
            image_array = image_array.astype(float)
            image_array = (image_array - image_array.min()) / (image_array.max() - image_array.min())
            image_array = (image_array * 255).astype(np.uint8)
            
            # 创建PIL图像对象
            image_seg = Image.fromarray(image_array)
        else:
            # 对于非DICOM文件，使用原来的方法
            image_seg = Image.open(img_path)
        
        # 检查图像是否为横向
        if image_seg.width > image_seg.height:
            # 如果是横向图像,逆时针旋转90度使其变为竖直
            # rotate(90)表示逆时针旋转90度
            # expand=True 确保旋转后的整个图像都可见，不会被裁剪
            image_seg = image_seg.rotate(90, expand=True)
            print("用于焊缝分割的图像已逆时针旋转90度,变成竖直")
        # # 保存image_seg
        # image_seg.save("image_seg.jpg")
        # print("用于焊缝分割的图像已保存为 image_seg.jpg")
        
        unet = Unet()
        r_image = unet.detect_image(image_seg, count=False, name_classes=["background","weld_area"])
        r_image.save("resultni90.jpg")
        
        # 对r_image进行二值化处理
        r_image_array = np.array(r_image)
        gray_image = cv2.cvtColor(r_image_array, cv2.COLOR_RGB2GRAY)
        _, binary_image = cv2.threshold(gray_image, 1, 255, cv2.THRESH_BINARY)  # 二值化阈值为 1
        
        # 将二值化后的图像保存
        cv2.imwrite("binary_result.jpg", binary_image)
        print("二值化图像已保存为 binary_result.jpg")
        
        ## 统计二值化后区域每一列白色像素数量和X1
        y, x = binary_image.shape[:2]
        X1 = np.zeros(x)
        for ii in range(x):
            X1[ii] = np.sum(binary_image[:, ii] == 255)  # 255表示白色像素
        # 找出X1中的最大值对应的索引
        MaxX = np.argmax(X1)
        print(f"最多白色像素列: {MaxX}")
        # 从最大值对应的列开始，向左搜索左边界PX1
        PX1 = MaxX
        while PX1 > 1 and X1[PX1]>= 100:  # 500是阈值，可以调整X1[PX1]/y >= 0.1
            PX1 -= 1
        # 从最大值对应的列开始，向右搜索右边界PX2
        PX2 = MaxX
        while PX2 < x-1 and X1[PX2]>= 100:  # 5是阈值，可以调整
            PX2 += 1

        # 打印结果
        print(f"左边界 PX1: {PX1}")
        print(f"右边界 PX2: {PX2}")
        
        # 将PX1和PX2转换为旋转后图像的上下边界
        PY1 = PX1
        PY2 = PX2
        # 由于图像已顺时针旋转90度，原来的左右边界现在变成了上下边界
        print(f"旋转后的上边界 PY1: {PY1}")
        print(f"旋转后的下边界 PY2: {PY2}")
        
        # 截取焊缝区域
        image_seg = image_seg.rotate(-90, expand=True)   # 再顺时针旋转90
        weld_region = np.array(image_seg)[PY1:PY2, :]
        weld_region_image = Image.fromarray(weld_region)
        weld_region_image.save("weld_region_seg.jpg")
        print("焊缝区域图像已保存为 weld_region_seg.jpg")
        
        
        
        # 将binary_image顺时针旋转90度
        rotated_binary_image = cv2.rotate(binary_image, cv2.ROTATE_90_CLOCKWISE)
        print("二值化图像已顺时针旋转90度")

        weld_region = rotated_binary_image[PY1:PY2, : ]
        # 保存焊缝区域图像
        cv2.imwrite("weld_region.jpg", weld_region)
        print("焊缝区域图像已保存为 weld_region.jpg")
        
        return PY1, PY2






def process_large_image(image_path, model, window_size=(640, 640), step_size=(320, 320)):
    """
    处理大尺寸图像的函数。
    
    参数:
    image_path (str): 图像文件的路径
    model: 用于目标检测的模型
    window_size (tuple): 滑动窗口的大小，默认为(640, 640)
    step_size (tuple): 滑动窗口的步长，默认为(320, 320)
    
    返回:
    list: 包含所有检测结果的列表，每个检测结果是一个字典，
          包含边界框坐标、类别和置信度
    
    工作流程:
    1. 读取图像
    2. 使用滑动窗口遍历整个图像
    3. 对每个窗口进行目标检测,将检测结果调整到原图坐标系
    4. 使用非极大值抑制(NMS)合并重叠的检测框
    5. 返回最终的检测结果
    """

    # 缺陷检测模块
    image = read_image(img_path)
    img_height, img_width = image.shape[:2]
    
    # 图像方向：主办方将图像全处理为水平方向
    
    # 对于10张竖直的测试片将图像顺时针旋转为水平
    # if width > height:
    if img_height> img_width:
        # 顺时针旋转90度
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        print("用于探测的图像已顺时针旋转90度,变成水平")
    
    print("image.shape: ", image.shape)
    
    
    ## 子窗口探测
    all_detections = []
    for (x, y, window) in sliding_window(image, window_size, step_size):
        # 运行推理
        results = model.predict(window, save=False, imgsz=640, conf=0.5, device=[0,]) # [0,]
        
        print(f"子窗口 ({x}, {y}) 的探测结果:")
        
        # 处理检测结果
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls = int(box.cls)
                conf = float(box.conf)
                # 调整检测框坐标到原图尺寸
                x1, y1 = x1 + x, y1 + y
                x2, y2 = x2 + x, y2 + y
                print("类别")
                print(f"  类别: {classes[cls]}, 置信度: {conf:.2f}, 边界框: ({x1:.2f}, {y1:.2f}), ({x2:.2f}, {y2:.2f})")
                
                all_detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'class': cls,
                    'confidence': conf
                })
        
        print()  # 为每个子窗口的结果添加一个空行，以提高可读性
    
    # NMS 可多次合并，直到再无重复框
    # final_detections = non_max_suppression(all_detections)    
    final_detections = all_detections
    

    if seg :
        PY1, PY2 = segment_weld_area(img_path)
        # 确保缺陷框都位于焊缝内
        final_detections = filter_detections_within_weld(final_detections, PY1, PY2)
    
    print("最终检测结果:")
    for i, det in enumerate(final_detections):
        x1, y1, x2, y2 = map(int, det['bbox'])
        cls = det['class']
        conf = det['confidence']
        print(f"检测 {i+1}:")
        print(f"  类别: {classes[cls]}")
        print(f"  置信度: {conf:.2f}")
        print(f"  边界框: ({x1}, {y1}), ({x2}, {y2})")
        print()
    # 保存探测结果到txt文件
    file_stem = Path(img_path).stem
    output_dir = '/home/codes/DeepLearning/YOLOv8/predict_labels'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_txt = os.path.join(output_dir, f'{file_stem}.txt')
    
  
    with open(output_txt, 'w', encoding='utf-8') as f:
        for det in final_detections:
            x1, y1, x2, y2 = det['bbox']
            cls = det['class']
            
            # 计算中心点坐标和宽高
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1
            
           
            # 归一化坐标
            img_height, img_width = image.shape[:2]  
            normalized_center_x = center_x / img_width
            normalized_center_y = center_y / img_height
            normalized_width = width / img_width
            normalized_height = height / img_height
            # 写入结果，格式为: 类别 中心点x 中心点y 宽度 高度
            f.write(f"{cls} {normalized_center_x:.8f} {normalized_center_y:.8f} {normalized_width:.8f} {normalized_height:.8f}\n")
    
    print(f"探测结果已保存至: {output_txt}")
    
    # print(center_x,img_width,normalized_center_x)
    
    # 可视化预测结果
    for det in final_detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        cls = det['class']
        conf = det['confidence']
        
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{classes[cls]}: {conf:.2f}"
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    # 保存结果
    file_stem = Path(img_path).stem
    new_filename = file_stem + '_annotated01.jpg'  # 统一使用jpg格式保存
    output_path = f'/home/codes/DeepLearning/YOLOv8/predict_image_annotated/{new_filename}'
    cv2.imwrite(output_path, image)
    print(f"处理后的图像已保存至: {output_path}")
    
    return final_detections



if __name__ == '__main__':
    ## 主程序
    # 加载预训练的YOLOv8n模型
    cwd = Path.cwd()
    model_weights = cwd / "runs/detect/train51/weights/best.pt"  
    model = YOLO(model=model_weights)                              
    classes = ['concave', 'crack', 'lack_of_fusion', 'lack_of_penetration', 'porosity', 'slag', 'undercut', 'burn_through']
    
    # 输入检测文件夹的文件
    # src_dir = cwd / "viewer" / "images"
    # src = [x for x in src_dir.iterdir() if x.is_file()]

    src = ["/root/codes/DeepLearning/YOLOv8/viewer/cut_test/cut_0.jpg", 
           "/root/codes/DeepLearning/YOLOv8/viewer/cut_test/cut_1.jpg", 
           "/root/codes/DeepLearning/YOLOv8/viewer/cut_test/cut_2.jpg"]
    src = ["/home/codes/DeepLearning/YOLOv8/viewer/cut_test/T20 11081-1 255kv 3mA 32F 1S 700mm-1.tif"]
  
    seg = False

    for img_path in src:
        detections = process_large_image(img_path, model)
    
    
  
        