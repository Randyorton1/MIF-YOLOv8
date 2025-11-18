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
        # 对batch中的每张图像进行处理
        for i in range(x.shape[0]):
            # 将张量转换为PIL图像
            x_img = ToPILImage()(x[i])
            # 增加图像亮度
            x_cl1 = ToTensor()(self.changeLigth(x_img, 0)).unsqueeze_(0)
            x_cl2 = ToTensor()(self.changeLigth(x_img, 50)).unsqueeze_(0)
            x_cl3 = ToTensor()(self.changeLigth(x_img, 100)).unsqueeze_(0)
          
            # 调整图像对比度
            x_clahe4 = ToTensor()(self.CLAHE(x_img, 1)).unsqueeze_(0)
            x_clahe5 = ToTensor()(self.CLAHE(x_img, 2)).unsqueeze_(0)
            x_clahe6 = ToTensor()(self.CLAHE(x_img, 3)).unsqueeze_(0)
            # 保存处理后的图像
            x1.append(x_cl1)
            x2.append(x_cl2)
            x3.append(x_cl3)
            x4.append(x_clahe4)
            x5.append(x_clahe5)
            x6.append(x_clahe6)
            
        # 将处理后的图像转换为张量
        if x.device.type != 'cpu':
            x1 = torch.cat(x1, dim=0).to(x.device).half()
            x2 = torch.cat(x2, dim=0).to(x.device).half()
            x3 = torch.cat(x3, dim=0).to(x.device).half()
            x4 = torch.cat(x4, dim=0).to(x.device).half()
            x5 = torch.cat(x5, dim=0).to(x.device).half()
            x6 = torch.cat(x6, dim=0).to(x.device).half()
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
        x_cl = torch.cat((x1, x2, x3), dim=1)     # 拼接后为9通道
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
    def changeLigth(img_Image, bias):
        img_gray = np.asarray(img_Image.convert("RGB")).astype(np.uint32)
        img_gray = img_gray + bias
        img_gray[img_gray > 255] = 255
        img_gray = img_gray.astype(np.uint8)
        img_gray = Image.fromarray(img_gray,mode="RGB")
        return img_gray
    # @staticmethod
    # def changeLigth(img_Image, bias):    # 张勇：修改亮度调节函数，使用log变换
    #     img_gray = np.asarray(img_Image.convert("L")).astype(np.float32)  # 转换为灰度图并使用float32类型
    #     img_gray = np.log1p(img_gray)  # 应用log变换
    #     img_gray = img_gray / np.max(img_gray) * 255  # 归一化到0-255范围
    #     img_gray = img_gray.astype(np.uint8)  # 转换为uint8类型
    #     img_gray = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    #     return img_gray  # 返回numpy数组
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


    # def CLAHE(img_path, value):
    #     # 有限对比适应性直方图增强
    #     img_Image = cv2.imread(img_path,0)
    #     clahe = cv2.createCLAHE(clipLimit=value, tileGridSize=(8,8))
    #     result = clahe.apply(img_Image)
    #     return result
    
    # def changeLigth(img_path, bias=100):
    #     # 线性变换
    #     img_gray = np.asarray(img_Image.convert("L")).astype(np.float32)  # 转换为灰度图并使用float32类型
    #     img_gray = np.log1p(img_gray)  # 应用log变换
    #     img_gray = img_gray / np.max(img_gray) * 255  # 归一化到0-255范围
    #     img_gray = img_gray.astype(np.uint8)  # 转换为uint8类型
    #     # img_Image = Image.open(img_path)
    #     # img_gray = np.asarray(img_Image.convert("L")).astype(np.uint32)
    #     # img_gray = img_gray + bias
    #     # img_gray[img_gray > 255] = 255
    #     # img_gray = img_gray.astype(np.uint8)
    #     # img_gray = Image.fromarray(img_gray,mode="L")
    #     return img_gray

    
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240105data/images/E033-01_640_640_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JRGD-Ⅲ-JS03-RC163+004_2_891_1920_640.jpg'
    # image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/JYMZ-01-01-GA1-012_873_640_640.jpg'
    image_path = '/home/codes/DeepLearning/YOLOv8/data/20240221data/images/E033-01_897_2560_640.jpg'
    save_dir = cwd + 'testimages/'
    
    # -----------------------对原图进行线性变换------------------------------------
    save_dir_cl = save_dir + 'changeLight/'
    Path(save_dir_cl).mkdir(parents=True, exist_ok=True)

    img_Image = Image.open(image_path)
    img_gray = np.asarray(img_Image.convert("L")).astype(np.uint32)
    # img_gray = cv2.imread(image_path,0)
    for j in np.arange(0, 110, 50):
        img_gray = np.asarray(img_Image.convert("RGB")).astype(np.uint32)
        img_gray = np.power(img_gray / 255.0, j) * 255  # 应用伽马变换
        
        img_gray = img_gray + j
        img_gray[img_gray > 255] = 255
        img_gray = img_gray.astype(np.uint8)
        # img_gray = Image.fromarray(img_gray,mode="RGB")
        
        # img_log = np.log1p(img_gray)  # 应用log变换
        # img_log = img_log / np.max(img_log) * 255  # 归一化到0-255范围
        # img_log = img_log.astype(np.uint8) 
    
        print("saving image: ", save_dir + 'changeLigth_' + str(j) + '.jpg')
        cv2.imwrite(save_dir_cl + 'changeLigth_' + str(j) + '.jpg', img_gray)
    # -----------------------对原图进行CLAHE------------------------------------
    save_dir_clahe = save_dir + 'CLAHE/'
    # 确保保存目录存在
    Path(save_dir_clahe).mkdir(parents=True, exist_ok=True)
    
    # 读取图像路径为image_path的灰度图像
    img_Image = cv2.imread(image_path,0)
    # 遍历从1到3的整数，步长为1
    for j in range(1, 4, 1):
        
        clahe = cv2.createCLAHE(clipLimit=j, tileGridSize=(8,8))
        result = clahe.apply(img_Image)
        print("saving image: ", save_dir + 'CLAHE_' + str(j) + '.jpg')
        cv2.imwrite(save_dir_clahe + 'CLAHE_' + str(j) + '.jpg', result)
   


    # -----------------------测试MIF模块------------------------------------
    # 读取图片
    image = Image.open(image_path).convert("RGB")
    # 定义转换操作
    transform = transforms.Compose([
        transforms.Resize((640, 640)),  # 将图片缩放到指定大小
        transforms.ToTensor(),  # 将图片转化为张量
    ])
    # 对图片进行转换
    x = transform(image)
    # 将图片增加一个维度
    x = x.unsqueeze(0)  # 增加batch维度
    print("输入张量形状:", x.shape)
    # 创建一个MIF模块实例
    mif = MIF(3, 3)  # 假设输入和输出通道都是3
    # 使用MIF模块进行前向传播
    output = mif(x)

    # 将输出张量转换为PIL图像并保存
    output_image = ToPILImage()(output.squeeze(0).cpu())  # 移动到CPU并去掉batch维度
    output_image.save(cwd + 'output_feature_map.jpg')
    print("特征图已保存为: ", cwd + 'output_feature_map.jpg')
   
   
   
    # # -----------------------对原图进行MIF------------------------------------
    # # 读取图片
    # image = Image.open(image_path).convert("RGB")
    # # 定义转换操作
    # transform = transforms.Compose([
    #     transforms.Resize((640, 640)),  # 将图片缩放到指定大小
    #     transforms.ToTensor(),  # 将图片转化为张量
    # ])
    # # 对图片进行转换
    # x = transform(image)
    # # 将图片增加一个维度
    # x.unsqueeze_(0)
    # # print(x)
    # # 创建一个Bottleneck模块
    # mif = MIF(3, 3)
    # # 使用Bottleneck模块进行前向传播
    # output = mif(x)


    # # 将输出张量转换为PIL图像
    # output_image = ToPILImage()(output.squeeze(0))
    # output_image.save((cwd+'output.jpg'))
    
    

    # # -----------------------对原图进行线性变换------------------------------------
    # save_dir_cl = save_dir + 'changeLight/'

    # img_Image = Image.open(image_path)
    # img_gray = np.asarray(img_Image.convert("L")).astype(np.uint32)
    # for j in range(0.5, 1.0, 0.2):
    
    #     img_gray = j * np.log1p(img_gray)  # 应用log变换
    #     img_gray = img_gray / np.max(img_gray) * 255  # 归一化到0-255范围
    #     img_gray = img_gray.astype(np.uint8) 
        
    #     # img_cl = img_gray + j
    #     # img_cl[img_cl > 255] = 255
    #     # img_cl = img_cl.astype(np.uint8)
    #     img_cl = Image.fromarray(img_cl,mode="L")
    #     print("saving image: ", save_dir + 'changeLigth_' + str(j) + '.jpg')
    #     img_cl.save(save_dir_cl + 'changeLigth_' + str(j) + '.jpg')
    # # -----------------------对原图进行CLAHE------------------------------------
    # save_dir_clahe = save_dir + 'CLAHE/'
    # # 确保保存目录存在
    # Path(save_dir_cl).mkdir(parents=True, exist_ok=True)
    # img_Image = cv2.imread(image_path,0)
    # for j in range(20, 80, 20):
    #     clahe = cv2.createCLAHE(clipLimit=j, tileGridSize=(8,8))
    #     result = clahe.apply(img_Image)
    #     print("saving image: ", save_dir + 'CLAHE_' + str(j) + '.jpg')
    #     cv2.imwrite(save_dir_clahe + 'CLAHE_' + str(j) + '.jpg', result)

    # # -----------------------对原图进行MIF------------------------------------
    # # 读取图片
    # image = Image.open(image_path)
    # # 定义转换操作
    # transform = transforms.Compose([
    #     transforms.Resize((640, 640)),  # 将图片缩放到指定大小
    #     transforms.ToTensor(),  # 将图片转化为张量
    # ])
    # # 对图片进行转换
    # x = transform(image)
    # # 将图片增加一个维度
    # x.unsqueeze_(0)
    # # print(x)
    # # 创建一个Bottleneck模块
    # mif = MIF(3, 3)
    # # 使用Bottleneck模块进行前向传播
    # output = mif(x)


    # # 将输出张量转换为PIL图像
    # output_image = ToPILImage()(output.squeeze(0))
    # output_image.save((cwd+'output.jpg'))