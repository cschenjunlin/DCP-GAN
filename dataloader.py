import torch
import torch.utils.data as data

import os, math, random
from os.path import *
import numpy as np
import cv2

from glob import glob

class MatchData(data.Dataset):
    def __init__(self, root, train=True):
        self.train = train
        if self.train:
            self.type = 'train'
        else:
            self.type = 'test'
        self.root = root
        self.img_path = root + self.type + '/'
        self.imgs = os.listdir(self.img_path)
        self.length = len(self.imgs)
        img = cv2.imread(self.img_path + '0.bmp', 0)
        self.size = np.shape(img)[0]

    def __getitem__(self, index):

        index = index % self.length

        x = np.zeros((1, self.size // 4, self.size // 4), dtype='float32')
        y2 = np.zeros((1, self.size // 4 * 2, self.size // 4 * 2), dtype='float32')
        y3 = np.zeros((1, self.size // 4 * 3, self.size // 4 * 3), dtype='float32')
        y4 = np.zeros((1, self.size // 4 * 4, self.size // 4 * 4), dtype='float32')

        img = cv2.imread(self.img_path + str(index) + '.bmp', 0)
        # img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        imgX1 = cv2.resize(img, (self.size // 4, self.size // 4), interpolation=cv2.INTER_CUBIC)
        imgX2 = cv2.resize(img, (self.size // 2, self.size // 2), interpolation=cv2.INTER_CUBIC)
        imgX3 = cv2.resize(img, (self.size // 4 * 3, self.size // 4 * 3), interpolation=cv2.INTER_CUBIC)
        # imgX1 = img[::4, ::4]
        # imgX2 = img[::2, ::2]
        # index = np.array(range(self.size))
        # index = index[index % 4 != 3]
        # imgX3 = img[index][:, index]
        x[0, :, :] = imgX1 / 255.0
        y2[0, :, :] = imgX2 / 255.0
        y3[0, :, :] = imgX3 / 255.0
        y4[0, :, :] = img / 255.0

        [x, y2, y3, y4] = map(torch.from_numpy, [x, y2, y3, y4])

        return x, y2, y3, y4

    def __len__(self):
        return self.length

class MatchData04DB3(data.Dataset):
    def __init__(self, root):
        self.img_path = root
        self.imgs = os.listdir(self.img_path)
        self.length = len(self.imgs)
        img = cv2.imread(self.img_path + self.imgs[0], 0)
        self.shape = np.shape(img)

    def __getitem__(self, index):

        index = index % self.length

        x = np.zeros((1, self.shape[0] // 2, self.shape[1] // 2), dtype='float32')
        y2 = np.zeros((1, self.shape[0], self.shape[1]), dtype='float32')
        y3 = np.zeros((1, self.shape[0] // 2 * 3, self.shape[1] // 2 * 3), dtype='float32')
        y4 = np.zeros((1, self.shape[0] * 2, self.shape[1] * 2), dtype='float32')

        img = cv2.imread(self.img_path + self.imgs[index], 0)

        imgX1 = cv2.resize(img, (self.shape[1] // 2, self.shape[0] // 2), interpolation=cv2.INTER_CUBIC)
        imgX3 = cv2.resize(img, (self.shape[1] // 2 * 3, self.shape[0] // 2 * 3), interpolation=cv2.INTER_CUBIC)
        imgX4 = cv2.resize(img, (self.shape[1] * 2, self.shape[0] * 2), interpolation=cv2.INTER_CUBIC)

        x[0, :, :] = imgX1 / 255.0
        y2[0, :, :] = img / 255.0
        y3[0, :, :] = imgX3 / 255.0
        y4[0, :, :] = imgX4 / 255.0

        [x, y2, y3, y4] = map(torch.from_numpy, [x, y2, y3, y4])

        return x, y2, y3, y4

    def __len__(self):
        return self.length




