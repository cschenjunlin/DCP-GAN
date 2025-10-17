import torch
import numpy as np
import cv2
import os
import shutil
import platform
from Assess import calc_psnr, calc_ssim
import math

def mkdir(root):
    if os.path.exists(root) == True:
        shutil.rmtree(root)
    os.mkdir(root)

def SR_on_DB(model, img_path, SR_path, OD_path=[], device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):

    if len(OD_path) != 0:
        x2_path, x3_path, x4_path = OD_path
        psnr2 = 0
        ssim2 = 0
        psnr3 = 0
        ssim3 = 0
        psnr4 = 0
        ssim4 = 0

    [SRx2_path, SRx3_path, SRx4_path] = SR_path
    model.eval()
    mkdir(SRx2_path)
    mkdir(SRx3_path)
    mkdir(SRx4_path)
    FPs = os.listdir(img_path)
    img_count = 0

    for fp in range(len(FPs)):
        fp = str(fp+1)
        print('\r', '{}/{}'.format(int(fp), len(FPs)), end='     ')
        img_sub_path = img_path + fp + '/'
        SRx2_sub_path = SRx2_path + fp + '/'
        SRx3_sub_path = SRx3_path + fp + '/'
        SRx4_sub_path = SRx4_path + fp + '/'
        mkdir(SRx2_sub_path)
        mkdir(SRx3_sub_path)
        mkdir(SRx4_sub_path)
        if len(OD_path) != 0:
            x2_sub_path = x2_path + fp + '/'
            x3_sub_path = x3_path + fp + '/'
            x4_sub_path = x4_path + fp + '/'
        imgs = os.listdir(img_sub_path)
        img = cv2.imread(img_sub_path + imgs[0], 0)
        size = np.shape(img)

        img_count += len(imgs)

        for i in range(len(imgs)):
            saveX2 = np.zeros((1, 1, size[0] * 2, size[1] * 2), dtype='uint8')
            saveX3 = np.zeros((1, 1, size[0] * 3, size[1] * 3), dtype='uint8')
            saveX4 = np.zeros((1, 1, size[0] * 4, size[1] * 4), dtype='uint8')
            img = np.zeros((1, 1, size[0], size[1]), dtype='float32') + 1
            load = cv2.imread(img_sub_path + imgs[i], 0)
            img[0, 0, :, :] = load[:, :] / 255.0

            x2, x3, x4 = model(torch.from_numpy(img).to(device))
            saveX2[:, :, :, :] = x2.cpu().detach().numpy() * 255
            saveX3[:, :, :, :] = x3.cpu().detach().numpy() * 255
            saveX4[:, :, :, :] = x4.cpu().detach().numpy() * 255

            save_imgX2 = saveX2[0, 0, :, :]
            save_imgX3 = saveX3[0, 0, :, :]
            save_imgX4 = saveX4[0, 0, :, :]
            cv2.imwrite(SRx2_sub_path + imgs[i], save_imgX2)
            cv2.imwrite(SRx3_sub_path + imgs[i], save_imgX3)
            cv2.imwrite(SRx4_sub_path + imgs[i], save_imgX4)
            if len(OD_path) != 0:
                x2_img = cv2.imread(x2_sub_path + imgs[i], 0)
                x3_img = cv2.imread(x3_sub_path + imgs[i], 0)
                x4_img = cv2.imread(x4_sub_path + imgs[i], 0)
                psnr2 += calc_psnr(x2_img, save_imgX2)
                ssim2 += calc_ssim(x2_img, save_imgX2)
                psnr3 += calc_psnr(x3_img, save_imgX3)
                ssim3 += calc_ssim(x3_img, save_imgX3)
                psnr4 += calc_psnr(x4_img, save_imgX4)
                ssim4 += calc_ssim(x4_img, save_imgX4)

    print('')
    if len(OD_path) != 0:
        print('psnr2:{:6f}'.format(psnr2 / img_count))
        print('ssim2:{:6f}'.format(ssim2 / img_count))
        print('psnr3:{:6f}'.format(psnr3 / img_count))
        print('ssim3:{:6f}'.format(ssim3 / img_count))
        print('psnr4:{:6f}'.format(psnr4 / img_count))
        print('ssim4:{:6f}'.format(ssim4 / img_count))



def US_on_DB(img_path, US_path, OD_path=[]):

    if len(OD_path) != 0:
        x2_path, x3_path, x4_path = OD_path
        psnr2 = 0
        ssim2 = 0
        psnr3 = 0
        ssim3 = 0
        psnr4 = 0
        ssim4 = 0

    [USx2_path, USx3_path, USx4_path] = US_path
    mkdir(USx2_path)
    mkdir(USx3_path)
    mkdir(USx4_path)
    FPs = os.listdir(img_path)
    img_count = 0

    for fp in range(len(FPs)):
        fp = str(fp + 1)
        print('\r', '{}/{}'.format(int(fp), len(FPs)), end='     ')
        img_sub_path = img_path + fp + '/'
        USx2_sub_path = USx2_path + fp + '/'
        USx3_sub_path = USx3_path + fp + '/'
        USx4_sub_path = USx4_path + fp + '/'
        mkdir(USx2_sub_path)
        mkdir(USx3_sub_path)
        mkdir(USx4_sub_path)
        if len(OD_path) != 0:
            x2_sub_path = x2_path + fp + '/'
            x3_sub_path = x3_path + fp + '/'
            x4_sub_path = x4_path + fp + '/'
        imgs = os.listdir(img_sub_path)

        img_count += len(imgs)

        for i in range(len(imgs)):
            img = cv2.imread(img_sub_path + imgs[i], 0)
            shape = np.shape(img)
            save_imgX2 = cv2.resize(img, (shape[1] * 2, shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            save_imgX3 = cv2.resize(img, (shape[1] * 3, shape[0] * 3), interpolation=cv2.INTER_CUBIC)
            save_imgX4 = cv2.resize(img, (shape[1] * 4, shape[0] * 4), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(USx2_sub_path + imgs[i], save_imgX2)
            cv2.imwrite(USx3_sub_path + imgs[i], save_imgX3)
            cv2.imwrite(USx4_sub_path + imgs[i], save_imgX4)
            if len(OD_path) != 0:
                x2_img = cv2.imread(x2_sub_path + imgs[i], 0)
                x3_img = cv2.imread(x3_sub_path + imgs[i], 0)
                x4_img = cv2.imread(x4_sub_path + imgs[i], 0)
                psnr2 += calc_psnr(x2_img, save_imgX2)
                ssim2 += calc_ssim(x2_img, save_imgX2)
                psnr3 += calc_psnr(x3_img, save_imgX3)
                ssim3 += calc_ssim(x3_img, save_imgX3)
                psnr4 += calc_psnr(x4_img, save_imgX4)
                ssim4 += calc_ssim(x4_img, save_imgX4)

    print('')
    if len(OD_path) != 0:
        print('psnr2:{:6f}'.format(psnr2 / img_count))
        print('ssim2:{:6f}'.format(ssim2 / img_count))
        print('psnr3:{:6f}'.format(psnr3 / img_count))
        print('ssim3:{:6f}'.format(ssim3 / img_count))
        print('psnr4:{:6f}'.format(psnr4 / img_count))
        print('ssim4:{:6f}'.format(ssim4 / img_count))

if __name__ == '__main__':
    NetName = 'Gbaby3_pretrain'
    model = torch.load('./models/{}.pth'.format(NetName))
    img_root = './data/BabyDatabase250/'
    OD_path = ['./data/BabyDatabase500/',
               './data/BabyDatabase750/',
               './data/BabyDatabase1000/']
    SR_root = './babySR{}/'.format(NetName)
    # US_root = './babyUS/'
    mkdir(SR_root)
    # mkdir(US_root)
    SRx2_root = SR_root + 'x2/'
    mkdir(SRx2_root)
    SRx3_root = SR_root + 'x3/'
    mkdir(SRx3_root)
    SRx4_root = SR_root + 'x4/'
    mkdir(SRx4_root)
    # USx2_root = US_root + 'x2/'
    # mkdir(USx2_root)
    # USx3_root = US_root + 'x3/'
    # mkdir(USx3_root)
    # USx4_root = US_root + 'x4/'
    # mkdir(USx4_root)

    print('SR')
    SR_path = [SRx2_root, SRx3_root, SRx4_root]
    SR_on_DB(model, img_root, SR_path, OD_path=OD_path)
    # print('US')
    # US_path = [USx2_root, USx3_root, USx4_root]
    # US_on_DB(img_root, US_path, OD_path)
