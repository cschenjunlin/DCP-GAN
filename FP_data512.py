import numpy as np
import cv2
import os
import shutil
import random
from Histogram import histogram_specification


def mkdir(root):
    if os.path.exists(root) == True:
        shutil.rmtree(root)
    os.mkdir(root)

target_path = '../FP_data/FVC2006/Dbs/DB1_A/'
target_imgs = os.listdir(target_path)

root = '../adult1000/'
mask_path = '../adultSeg1000/'
save_root = '../super_data_1000/'
train_path = save_root + 'train/'
test_path = save_root + 'test/'
mkdir(save_root)
mkdir(train_path)
mkdir(test_path)
size = 512
cut_rate = 30

back_root = '../background/'
types = ['cap', 'opi']
backimgs = dict()
for t in types:
    backs = []
    back_path = back_root + t + '/'
    imgs = os.listdir(back_path)
    for i in range(len(imgs)):
        back = cv2.imread(back_path + imgs[i], 0)
        back = cv2.resize(back, (600, 800)).astype(int)
        backs.append(back)
    backimgs[t] = backs

train_count = 0
test_count = 0
imgs = os.listdir(root)
fpNum = 12
fingerNum = len(imgs) // fpNum
for i in range(fingerNum):
    fpList = list(range(fpNum))
    random.shuffle(fpList)
    for j in range(fpNum):
        name = str(i+1) + '_' + str(fpList[j]+1) + '.bmp'
        print(name)
        img = cv2.imread(root + name, 0)
        mask = cv2.imread(mask_path + name, 0)
        shape = np.shape(img)
        index = np.where(mask == 255)
        center0 = (int(np.mean(index[0])), int(np.mean(index[1])))

        for r in range(cut_rate):
            b = random.randint(0, 2)
            light = random.uniform(0.8, 1.2)
            if light > 1:
                imgWithB = 255 - (255 - img) * (2 - light)
            else:
                imgWithB = img * light
            if b < 2:
                back_img = backimgs[types[b]][random.randint(0, len(backimgs[types[b]])-1)]
                imgWithB = imgWithB - back_img
            # center = (center0[0] + random.randint(-100, 100), center0[1] + random.randint(-100, 100))
            center = (random.randint(0, shape[0] - size) + size // 2, random.randint(0, shape[1] - size) + size // 2)

            row_start = center[0] - size // 2
            if row_start < 0:
                row_start = 0
            row_end = row_start + size
            if row_end > shape[0]:
                row_end = shape[0]
                row_start = row_end - size
            col_start = center[1] - size // 2
            if col_start < 0:
                col_start = 0
            col_end = col_start + size
            if col_end > shape[1]:
                col_end = shape[1]
                col_start = col_end - size

            img_tmp = np.zeros((size, size), dtype='uint8') + imgWithB[row_start:row_end, col_start:col_end]
            # t = random.randint(0, len(target_imgs) - 1)
            # target_img = cv2.imread(target_path + target_imgs[t], 0)
            # img_tmp = histogram_specification(img_tmp, target_img)
            # for iteration in range(1):
            #     img_tmp = (img_tmp - np.mean(img_tmp)) / np.std(img_tmp) * 97.2975 + 124.3329
            #     img_tmp[img_tmp > 255] = 255
            #     img_tmp[img_tmp < 0] = 0
            if j < 9:
                cv2.imwrite(train_path + str(train_count) + '.bmp', img_tmp)
                train_count += 1
            else:
                cv2.imwrite(test_path + str(test_count) + '.bmp', img_tmp)
                test_count += 1

