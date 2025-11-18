import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.transforms import ToPILImage, ToTensor
from pathlib import Path
import cv2
import numpy as np
from torchvision.transforms import ColorJitter

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        # 调整x的数据类型
        # x = x.cuda(1)
        return self.act(self.conv(x))

class BottleNeck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        # 调整x的数据类型
        # x = x.cuda(1)
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
    
class MIF(nn.Module):
    """MIF module."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a MIF module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        self.brightness_jitter1 = ColorJitter(brightness=[1.4,1.5 ])
        self.brightness_jitter2 = ColorJitter(brightness=[1.8,1.9 ])
        self.brightness_jitter3 = ColorJitter(brightness=[2.0,2.1])
        self.contrast_jitter1 = ColorJitter(contrast=[1.3, 1.4])
        self.contrast_jitter2 = ColorJitter(contrast=[1.7, 1.8])
        self.contrast_jitter3 = ColorJitter(contrast=[2.0, 2.2])
        self.bn1 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn2 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn3 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.cv1 = Conv(c1*3, c1, 1, 1)
        self.bn4 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn5 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn6 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.cv2 = Conv(c1*3, c1, 1, 1)
        self.cv3 = Conv(c1*2, c1, 1, 1)
        
        # 引入自适应权重参数，这使得模型能够在训练过程中学习到不同特征分支的重要性
        # 所有权重初始化为1 （随着训练进行，这些权重会逐渐调整，以反映各个分支对最终输出的贡献程度。）
        self.adaptive_weight = nn.Parameter(torch.ones(6))  
        
    def forward(self, x):
        """ 把图像生成多图后，再进行融合 """
        # Apply brightness and contrast adjustments directly on tensors
        # 直接在Tensor上进行这些操作，利用PyTorch的内置函数如torchvision.transforms.ColorJitter来进行亮度和对比度的调整
        x_cl1 = self.brightness_jitter1(x)
        x_cl2 = self.brightness_jitter2(x)
        x_cl3 = self.brightness_jitter3(x)
        x_clahe4 = self.contrast_jitter1(x)
        x_clahe5 = self.contrast_jitter2(x)
        x_clahe6 = self.contrast_jitter3(x)
        
         # 将输出张量转换为PIL图像并保存
        for i in range(x_cl3.shape[0]):
            output_image = ToPILImage()(x_cl3[i].cpu())  # 获取每张图像的输出并移动到CPU
            output_image.save(f'x_cl1_{i}.jpg')  # 保存每张输出图像
            print(f"亮度调整后的图像已保存为:x_cl1_{i}.jpg")
     
 
        # Process through bottleneck layers with adaptive weighting
        # 对图像进行亮度和对比度调整后，通过Bottleneck层进行特征提取，并加权融合不同处理后的图像特征
        x1 = self.bn1(x_cl1) * self.adaptive_weight[0]  # 权重层可调整每个分支的重要性
        x2 = self.bn2(x_cl2) * self.adaptive_weight[1]   # self.adaptive_weight 是一个可学习的参数
        x3 = self.bn3(x_cl3) * self.adaptive_weight[2]
        x4 = self.bn4(x_clahe4) * self.adaptive_weight[3]
        x5 = self.bn5(x_clahe5) * self.adaptive_weight[4]
        x6 = self.bn6(x_clahe6) * self.adaptive_weight[5]
        # print("x1 shape after bn1:", x1.shape)   # torch.Size([4, 3, 640, 640])
        
        
        x_cl = torch.cat((x1, x2, x3), dim=1)     # 拼接后为[4, 9, 640, 640] 其中每张图像是其三张处理图像进行通道维度的叠加3+3+3=9
        # print("x_cl shape after bn1, bn2, bn3:", x_cl.shape)
        x_cl = self.cv1(x_cl)      # cv1卷积后为3通道
        
        x_clahe = torch.cat((x4, x5, x6), dim=1)   # 拼接后为9通道
        # print("x_clahe shape after bn4, bn5, bn6:", x_clahe.shape)
        x_clahe = self.cv2(x_clahe)  # cv2卷积后为3通道
        
        y = torch.cat((x_cl, x_clahe), dim=1)    # 拼接后为6通道
        y = self.cv3(y)       # cv3卷积后为3通道
        # print("Final output shape before cv3:", y.shape) 
        return y
      
    
    

if __name__ == "__main__":

    cwd = __file__.replace(Path(__file__).name, '')
    
   
    save_dir = cwd + 'testimages/'
    # -----------------------测试MIF模块------------------------------------
    image_paths = ['/home/codes/DeepLearning/YOLOv8/data/20240221data/images/E033-01_897_2560_640.jpg',
                  '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JRGD-3-JS04-RC117+007LWR1_640_1920_640.jpg',
                  '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/LNX-LT-KEL010-205-Y+054_02_12160_1196_640.jpg',
                   '/home/codes/DeepLearning/YOLOv8/data/20240221data/viz/XQⅢ-BA004+M061_01_904_19840_640.jpg',
                   
                 ]
    image_paths = ['/home/codes/DeepLearning/YOLOv8/data/20250108data/images/02_sub54.jpg']
    image_paths = ['/home/codes/DeepLearning/YOLOv8/data/20250108data/images/XQⅡ-BA315-M004_01_7040_892_640.jpg']
    
    # 定义转换操作
    transform = transforms.Compose([
        transforms.Resize((640, 640)),  # 将图片缩放到指定大小
        transforms.ToTensor(),  # 将图片转化为张量
    ])
    # 存储转换后的张量
    batch_images = []
    # 遍历每个图像路径，读取并转换图像
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        x = transform(image)  # 对图片进行转换
        batch_images.append(x)  # 将转换后的张量添加到列表
    
    # 将所有张量拼接成一个批次
    x_batch = torch.stack(batch_images)  # 形状: (batch_size, 3, 640, 640)
    print("输入张量形状:", x_batch.shape)
    
    # 创建一个MIF模块实例
    mif = MIF(3, 3)  # 假设输入和输出通道都是3
    # 使用MIF模块进行前向传播
    output = mif(x_batch)
    
    # 将输出张量转换为PIL图像并保存
    for i in range(output.shape[0]):
        output_image = ToPILImage()(output[i].cpu())  # 获取每张图像的输出并移动到CPU
        output_image.save(save_dir + f'output_feature_map_{i}.jpg')  # 保存每张输出图像
        print(f"特征图已保存为: output_feature_map_{i}.jpg")
  
   
   