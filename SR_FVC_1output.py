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

def SR_on_DB(model, img_path, SR_path, OD_path='', device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):

    if len(OD_path) != 0:
        psnr = 0
        ssim = 0

    [SRx2_path,] = SR_path
    model.eval()
    mkdir(SRx2_path)
    imgs = os.listdir(img_path)
    img = cv2.imread(img_path + imgs[0], 0)
    size = np.shape(img)

    batch_size = int(max(1, 16 // (2**math.ceil(math.log(math.ceil(max(size) / 16), 2)))))
    batch_num = len(imgs) // batch_size
    for i in range(batch_num):
        print('\r', '{}/{}'.format(i+1, batch_num), end='     ')
        saveX2 = np.zeros((batch_size, 1, size[0] * 4, size[1] * 4), dtype='uint8')
        img = np.zeros((batch_size, 1, size[0], size[1]), dtype='float32') + 1
        for b in range(batch_size):
            load = cv2.imread(img_path + imgs[i * batch_size + b], 0)
            img[b, 0, :, :] = load[:, :] / 255.0
        x2 = model(torch.from_numpy(img).to(device))
        saveX2[:, :, :, :] = x2.cpu().detach().numpy() * 255
        for b in range(batch_size):
            save_imgX2 = saveX2[b, 0, :, :]
            cv2.imwrite(SRx2_path + imgs[i * batch_size + b], save_imgX2)
            if len(OD_path) != 0:
                OD_img = cv2.imread(OD_path + imgs[i * batch_size + b], 0)
                psnr += calc_psnr(OD_img, save_imgX2)
                ssim += calc_ssim(OD_img, save_imgX2)

    if batch_num * batch_size < len(imgs):
        left = len(imgs) - batch_num * batch_size
        saveX2 = np.zeros((batch_size, 1, size[0] * 4, size[1] * 4), dtype='uint8')
        img = np.zeros((batch_size, 1, size, size), dtype='float32') + 255
        for b in range(left):
            load = cv2.imread(img_path + imgs[batch_num * batch_size + b], 0)
            img[b, 0, :, :] = load[:, :] / 255.0
        x2, _, __ = model(torch.from_numpy(img).to(device))
        saveX2[:, :, :, :] = x2.cpu().detach().numpy() * 255
        for b in range(left):
            save_imgX2 = saveX2[b, 0, :, :]
            cv2.imwrite(SRx2_path + imgs[batch_num * batch_size + b], save_imgX2)
            if len(OD_path) != 0:
                OD_img = cv2.imread(OD_path + imgs[batch_num * batch_size + b], 0)
                psnr += calc_psnr(OD_img, save_imgX2)
                ssim += calc_ssim(OD_img, save_imgX2)
    print('')
    if len(OD_path) != 0:
        print('psnr:{:6f}'.format(psnr / len(imgs)))
        print('ssim:{:6f}'.format(ssim / len(imgs)))



def US_on_DB(img_path, US_path, OD_path=''):

    if len(OD_path) != 0:
        psnr = 0
        ssim = 0

    imgs = os.listdir(img_path)
    for i in range(len(imgs)):
        print('\r', '{}/{}'.format(i + 1, len(imgs)), end='     ')
        img = cv2.imread(img_path + imgs[i], 0)
        shape = np.shape(img)
        save_imgX4 = cv2.resize(img, (shape[1] * 2, shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(US_path + imgs[i], save_imgX4)
        if len(OD_path) != 0:
            OD_img = cv2.imread(OD_path + imgs[i], 0)
            psnr += calc_psnr(OD_img, save_imgX4)
            ssim += calc_ssim(OD_img, save_imgX4)

    print('')
    if len(OD_path) != 0:
        print('psnr:{:6f}'.format(psnr / len(imgs)))
        print('ssim:{:6f}'.format(ssim / len(imgs)))

if __name__ == "__main__":
    NetName = 'SRDenseNet'
    model = torch.jit.load('./models/{}.pt'.format(NetName))
    model = model.cuda()
    DBs = ['04DB3B']
    img_root = './data/FVC_DS/'
    SRsave_root = './FVC_SR{}/'.format(NetName)
    USsave_root = './FVC_US/'
    mkdir(SRsave_root)
    # mkdir(USsave_root)
    # SRx2_root = save_root + 'x2/'
    # mkdir(SRx2_root)
    # SRx3_root = save_root + 'x3/'
    # mkdir(SRx3_root)
    # SRx4_root = save_root + 'x4/'
    # mkdir(SRx4_root)
    # USx2_root = save_root + 'USx2/'
    # mkdir(USx2_root)
    # USx3_root = save_root + 'USx3/'
    # mkdir(USx3_root)
    # USx4_root = save_root + 'USx4/'
    # mkdir(USx4_root)
    for db in DBs:
        print(db)
        SR_path = SRsave_root + db
        US_path = USsave_root + db
        mkdir(SR_path)
        # mkdir(US_path)
        img_path = img_root + db + '/'
        SRx2_path = SR_path + '/x2/'
        mkdir(SRx2_path)
        # USx2_path = US_path + '/x2/'
        # USx3_path = US_path + '/x3/'
        # USx4_path = US_path + '/x2/'
        # mkdir(USx2_path)
        # mkdir(USx3_path)
        # mkdir(USx4_path)
        print('SR')
        SR_path = [SRx2_path,]
        SR_on_DB(model, img_path, SR_path, './data/FVC_OD/' + db + '/' if (db != '06DB1' and db != '06DB1B') else '')
        # print('US')
        # # US_path = [USx2_path, USx3_path, USx4_path]
        # US_on_DB(img_path, USx4_path, OD_path='./data/FVC_OD/02DB1/')#'./data/FVC_OD/' + db + '/' if db != '06DB1' else '')
