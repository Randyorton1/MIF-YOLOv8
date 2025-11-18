# 拆分数据集，生成train.txt, val.txt, trainval.txt, test.txt
import os
import random

# 7:2:1
trainval_percent = 0.9  
train_percent = 0.8
data_dir = "data"
txtfilepath = os.path.join(data_dir, "labels")
txtsavepath = os.path.join(data_dir, "ImageSets")
imagepath = os.path.join(data_dir, "images")
total_txt = os.listdir(txtfilepath)

if not os.path.exists(txtsavepath):
    os.makedirs(txtsavepath)

num = len(total_txt)
list = range(num)
tv = int(num * trainval_percent)
tr = int(tv * train_percent)
trainval = random.sample(list, tv)
train = random.sample(trainval, tr)



ftrainval = open(os.path.join(txtsavepath,"trainval.txt"), 'w')
ftest = open(os.path.join(txtsavepath,"test.txt"), 'w')
ftrain = open(os.path.join(txtsavepath,"train.txt"), 'w')
fval = open(os.path.join(txtsavepath,"val.txt"), 'w')

# 返回当前工作目录
wd = os.getcwd()
print(wd)



for i in list:
    # name = total_txt[i][:-4] + '\n'
    # txt文件中保存图片的全路径
    name = os.path.join(wd, imagepath, total_txt[i][:-4] + '.jpg\n')
    if i in trainval:
        ftrainval.write(name)
        if i in train:
            ftrain.write(name)
        else:
            fval.write(name)
    else:
        ftest.write(name)

ftrainval.close()
ftrain.close()
fval.close()
ftest.close()
