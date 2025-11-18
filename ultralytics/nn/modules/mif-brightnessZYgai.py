import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.transforms import ToPILImage, ToTensor
from pathlib import Path
import cv2
import numpy as np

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
        self.bn1 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn2 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn3 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.cv1 = Conv(c1*3, c1, 1, 1)
        self.bn4 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn5 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.bn6 = BottleNeck(c1, c2, shortcut, g, k, e)
        self.cv2 = Conv(c1*3, c1, 1, 1)
        self.cv3 = Conv(c1*2, c1, 1, 1)

    def forward(self, x):
        """ 把图像生成多图后，再进行融合 """
        x1,x2,x3,x4,x5,x6 = [],[],[],[],[],[]
        
        # 遍历批次中的每张图像i
        for i in range(x.shape[0]):
            # 将张量转换为PIL图像
            x_img = ToPILImage()(x[i])
            # 增加图像亮度
            x_cl1 = ToTensor()(self.changeLigth(x_img, 1)).unsqueeze_(0)
            x_cl2 = ToTensor()(self.changeLigth(x_img, 10)).unsqueeze_(0)
            x_cl3 = ToTensor()(self.changeLigth(x_img, 20)).unsqueeze_(0)
          
            # 调整图像对比度
            x_clahe4 = ToTensor()(self.CLAHE(x_img, 1)).unsqueeze_(0)
            x_clahe5 = ToTensor()(self.CLAHE(x_img, 2)).unsqueeze_(0)
            x_clahe6 = ToTensor()(self.CLAHE(x_img, 3)).unsqueeze_(0)
            # 保存处理后的图像
            x1.append(x_cl1)     # 存储一个批次图像经过处理后的图像，共batchsize张
            x2.append(x_cl2)
            x3.append(x_cl3)
            x4.append(x_clahe4)
            x5.append(x_clahe5)
            x6.append(x_clahe6)
            
        # 将处理后的图像转换为张量
        if x.device.type != 'cpu':
            x1 = torch.cat(x1, dim=0).to(x.device)    # .half() 去掉可解决报错问题
            x2 = torch.cat(x2, dim=0).to(x.device)
            x3 = torch.cat(x3, dim=0).to(x.device)
            x4 = torch.cat(x4, dim=0).to(x.device)
            x5 = torch.cat(x5, dim=0).to(x.device)
            x6 = torch.cat(x6, dim=0).to(x.device)   
        else:
            x1 = torch.cat(x1, dim=0).to(x.device)
            x2 = torch.cat(x2, dim=0).to(x.device)
            x3 = torch.cat(x3, dim=0).to(x.device)
            x4 = torch.cat(x4, dim=0).to(x.device)
            x5 = torch.cat(x5, dim=0).to(x.device)
            x6 = torch.cat(x6, dim=0).to(x.device)
            
         # 打印每个中间输出的形状
        print("x1 shape:", x1.shape)
        print("x2 shape:", x2.shape)
        print("x3 shape:", x3.shape)
        print("x4 shape:", x4.shape)
        print("x5 shape:", x5.shape)
        print("x6 shape:", x6.shape)
        
        # 融合两路图像
        x1 = self.bn1(x1)   # 3通道
        x2 = self.bn2(x2)   # 3通道
        x3 = self.bn3(x3)   # 3通道
        print("x1 shape after bn1:", x1.shape)   # torch.Size([4, 3, 640, 640])
        print("x2 shape after bn2:", x2.shape)
        x_cl = torch.cat((x1, x2, x3), dim=1)     # 拼接后为[4, 9, 640, 640] 其中每张图像是其三张处理图像进行通道维度的叠加3+3+3=9
        print("x_cl shape after bn1, bn2, bn3:", x_cl.shape)
        x_cl = self.cv1(x_cl)      # cv1卷积后为3通道
        x4 = self.bn4(x4)
        x5 = self.bn5(x5)
        x6 = self.bn6(x6)
        x_clahe = torch.cat((x4, x5, x6), dim=1)   # 拼接后为9通道
        print("x_clahe shape after bn4, bn5, bn6:", x_clahe.shape)
        x_clahe = self.cv2(x_clahe)  # cv2卷积后为3通道
        y = torch.cat((x_cl, x_clahe), dim=1)    # 拼接后为6通道
        y = self.cv3(y)       # cv3卷积后为3通道
        print("Final output shape before cv3:", y.shape) 
        return y
    

    @staticmethod
    def changeLigth(img_Image, bias):    # 张勇：修改亮度调节函数，使用log变换
        img_array = np.asarray(img_Image.convert("RGB")).astype(np.float32)  # 转换为float32类型以便做对数变换
        img_array = img_array / 255.0  # 归一化到0-1范围
        img_log = np.log1p(img_array * bias)  # 应用对数变换
        img_log = (img_log / np.max(img_log)) * 255  # 归一化到0-255范围
        img_log = img_log.astype(np.uint8)  # 转换为uint8类型
        return img_log  # 返回numpy数组
    
    @staticmethod
    def CLAHE(img_PIL, value):
        # 有限对比适应性直方图增强
        img_np = np.array(img_PIL)
        img_Image = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=value, tileGridSize=(8,8))
        result = clahe.apply(img_Image) 
        # 把result转换为三通道图像
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)
        return result
    

if __name__ == "__main__":

    cwd = __file__.replace(Path(__file__).name, '')
    
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240105data/images/E033-01_640_640_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JRGD-Ⅲ-JS03-RC163+004_2_891_1920_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JYMZ-01-01-GA1-012_873_640_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/E033-01_897_2560_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JRGD-3-JS04-RC117+007LWR1_640_1920_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/LNX-LT-KEL010-205-Y+054_02_12160_1196_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/viz/XQⅢ-BA004+M061_01_904_19840_640.jpg'
    save_dir = cwd + 'testimages/'
    image_paths = ['/home/codes/DeepLearning/YOLOv8/data/20240221data/images/E033-01_897_2560_640.jpg',
                  '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JRGD-3-JS04-RC117+007LWR1_640_1920_640.jpg',
                  '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/LNX-LT-KEL010-205-Y+054_02_12160_1196_640.jpg',
                   '/home/codes/DeepLearning/YOLOv8/data/20240221data/viz/XQⅢ-BA004+M061_01_904_19840_640.jpg'
                 ]
    # -----------------------对原图进行对数变换------------------------------------
    save_dir_cl = save_dir + 'changeLight/'
    Path(save_dir_cl).mkdir(parents=True, exist_ok=True)
    # 遍历每个图像路径，读取并转换图像
    for image_path in image_paths:
        # 读取图像路径为image_path的灰度图像
        img_Image = Image.open(image_path)
        img_array = np.asarray(img_Image.convert("RGB")).astype(np.float32)  # 转换为float32类型以便做对数变换
        img_array = img_array / 255.0  # 归一化到0-1范围
        
        base_filename = Path(image_path).stem  #  从路径中提取图像的基本文件名（不带扩展名）
        for j in np.arange(1,30,10):
            img_log = np.log1p(img_array * j)  # 应用对数变换
            img_log = (img_log / np.max(img_log)) * 255  # 归一化到0-255范围
            img_log = img_log.astype(np.uint8)  # 转换为uint8类型
            
            # 保存图像时使用基础文件名和当前的 j 值
            output_filename = f'{base_filename}_changeLigth_{j}.jpg'
            print("saving image: ", output_filename)
            cv2.imwrite(save_dir_cl + output_filename, img_log)
    
    # -----------------------对原图进行CLAHE------------------------------------
    save_dir_clahe = save_dir + 'CLAHE/'
    # 确保保存目录存在
    Path(save_dir_clahe).mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        # 读取图像路径为image_path的灰度图像
        img_Image = cv2.imread(image_path,0)
        base_filename = Path(image_path).stem
        # 遍历从1到3的整数，步长为1
        for j in range(1, 4, 1):
            clahe = cv2.createCLAHE(clipLimit=j, tileGridSize=(8,8))
            result = clahe.apply(img_Image)
            
            output_filename = f'{base_filename}_CLAHE_{j}.jpg'
            print("saving image: ", output_filename)
            cv2.imwrite(save_dir_clahe + output_filename, result)
    


    # -----------------------测试MIF模块------------------------------------
    image_paths = ['/home/codes/DeepLearning/YOLOv8/data/20240221data/images/E033-01_897_2560_640.jpg',
                  '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JRGD-3-JS04-RC117+007LWR1_640_1920_640.jpg',
                  '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/LNX-LT-KEL010-205-Y+054_02_12160_1196_640.jpg',
                   '/home/codes/DeepLearning/YOLOv8/data/20240221data/viz/XQⅢ-BA004+M061_01_904_19840_640.jpg'
                 ]
   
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
  
   
   