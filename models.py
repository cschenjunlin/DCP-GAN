import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
import pandas as pd

class Generator(nn.Module):
    """
    feature extract network
    """

    def __init__(self, device, pretrain=True):
        super(Generator, self).__init__()
        self.device = device
        self.fNum = 32
        self.bNum = 6
        self.BlockNum = 3
        self.deep = 4

        for X in ['X1']:
            for i in range(self.BlockNum):
                for j in range(self.bNum):
                    if j != 0:
                        self.add_module(X + 'BottleNorm_{}_{}'.format(i + 1, j + 1),
                                        nn.BatchNorm2d(self.fNum * (j + 1)))
                        self.add_module(X + 'BottleAct_{}_{}'.format(i + 1, j + 1),
                                        nn.LeakyReLU(inplace=True))
                        self.add_module(X + 'Bottle_{}_{}'.format(i + 1, j + 1),
                                        nn.Conv2d(self.fNum * (j + 1), self.fNum, 1))
                    self.add_module(X + 'DenseNorm_{}_{}'.format(i + 1, j + 1), nn.BatchNorm2d(self.fNum))
                    self.add_module(X + 'DenseAct_{}_{}'.format(i + 1, j + 1), nn.LeakyReLU(inplace=True))
                    self.add_module(X + 'Dense_{}_{}'.format(i + 1, j + 1),
                                    nn.Conv2d(self.fNum, self.fNum, 3, padding=1))

        for i in range(self.BlockNum+1):
            if i != 0:
                self.add_module('BottleNorm{}'.format(i),
                                nn.BatchNorm2d(self.fNum * (i + 1)))
                self.add_module('BottleAct{}'.format(i),
                                nn.LeakyReLU(inplace=True))
                self.add_module('Bottle{}'.format(i),
                                nn.Conv2d(self.fNum * (i + 1), self.fNum, 1))
                self.add_module('ConvNorm{}'.format(i),
                                nn.BatchNorm2d(self.fNum))
                self.add_module('ConvAct{}'.format(i),
                                nn.LeakyReLU(inplace=True))
            for j in range(4):
                self.add_module('Conv{}_{}'.format(i, j * 2 + 3),
                                nn.Conv2d(1 if i == 0 else self.fNum, self.fNum, j * 2 + 3, padding=j + 1))
            self.add_module('CatNorm{}'.format(i),
                            nn.BatchNorm2d(self.fNum * 4))
            self.add_module('CatAct{}'.format(i),
                            nn.LeakyReLU(inplace=True))
            self.add_module('Cat{}'.format(i),
                            nn.Conv2d(self.fNum * 4, self.fNum, 1))

        self.superNorm = nn.BatchNorm2d(self.fNum)
        self.superAct = nn.LeakyReLU(inplace=True)
        for i in [2, 3, 4]:
            self.add_module('SuperConvX{}'.format(i),
                            nn.Conv2d(self.fNum, i**2, 3, padding=1))
            self.add_module('SuperPoolX{}'.format(i),
                            nn.PixelShuffle(i))
            self.add_module('SuperActX{}'.format(i),
                            nn.Sigmoid())

        if pretrain:
            self._pretrain_weights()
        else:
            self._initialize_weights()

    def _pretrain_weights(self):
        pretrained_model = torch.load('./models/G_pretrain.pth')
        pretrained_dict = pretrained_model.state_dict()
        model_dict = self.state_dict()

        # 1. filter out unnecessary keys
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        # 2. overwrite entries in the existing state dict
        model_dict.update(pretrained_dict)
        # 3. load the new state dict
        self.load_state_dict(model_dict)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def _add_mutiscale(self, x, i):
        if i != 0:
            BottleNorm = getattr(self, 'BottleNorm{}'.format(i))
            BottleAct = getattr(self, 'BottleAct{}'.format(i))
            Bottle = getattr(self, 'Bottle{}'.format(i))
            ConvNorm = getattr(self, 'ConvNorm{}'.format(i))
            ConvAct = getattr(self, 'ConvAct{}'.format(i))
            x = ConvAct(ConvNorm(Bottle(BottleAct(BottleNorm(x)))))
        Conv3 = getattr(self, 'Conv{}_{}'.format(i, 3))
        Conv5 = getattr(self, 'Conv{}_{}'.format(i, 5))
        Conv7 = getattr(self, 'Conv{}_{}'.format(i, 7))
        Conv9 = getattr(self, 'Conv{}_{}'.format(i, 9))
        xCat = torch.cat((Conv3(x), Conv5(x), Conv7(x), Conv9(x)), dim=1)
        CatNorm = getattr(self, 'CatNorm{}'.format(i))
        CatAct = getattr(self, 'CatAct{}'.format(i))
        Cat = getattr(self, 'Cat{}'.format(i))

        return Cat(CatAct(CatNorm(xCat)))

    def _dense_block(self, x, i, X):

        DenseNorm = getattr(self, X + 'DenseNorm_{}_1'.format(i))
        DenseAct = getattr(self, X + 'DenseAct_{}_1'.format(i))
        Dense = getattr(self, X + 'Dense_{}_1'.format(i))
        DenseNet = Dense(DenseAct(DenseNorm(x)))
        if self.bNum == 1:
            return DenseNet
        for j in range(2, self.bNum + 1):
            DenseNet = torch.cat((DenseNet, x), dim=1)
            BottleNorm = getattr(self, X + 'BottleNorm_{}_{}'.format(i, j))
            BottleAct = getattr(self, X + 'BottleAct_{}_{}'.format(i, j))
            Bottle = getattr(self, X + 'Bottle_{}_{}'.format(i, j))
            DenseNorm = getattr(self, X + 'DenseNorm_{}_{}'.format(i, j))
            DenseAct = getattr(self, X + 'DenseAct_{}_{}'.format(i, j))
            Dense = getattr(self, X + 'Dense_{}_{}'.format(i, j))
            x = Dense(DenseAct(DenseNorm(Bottle(BottleAct(BottleNorm(DenseNet))))))
        return x

    def ConvsX1(self, x):

        xCat = self._add_mutiscale(x, 0)
        for i in range(1, self.BlockNum + 1):
            x = self._dense_block(xCat if i == 1 else x,
                                  i, 'X1')
            xCat = torch.cat((xCat, x), dim=1)
            x = self._add_mutiscale(xCat, i)
        x = self.superAct(self.superNorm(x))

        return x

    def super2(self, x):

        x = self.SuperActX2(self.SuperPoolX2(self.SuperConvX2(x)))

        return x

    def super3(self, x):

        x = self.SuperActX3(self.SuperPoolX3(self.SuperConvX3(x)))

        return x

    def super4(self, x):

        x = self.SuperActX4(self.SuperPoolX4(self.SuperConvX4(x)))

        return x

    def forward(self, x):

        x = self.ConvsX1(x)

        x2 = self.super2(x)
        x3 = self.super3(x)
        x4 = self.super4(x)

        return x2, x3, x4

class Discriminator(nn.Module):
    """
    feature extract network
    """
    def __init__(self, device, mode):
        super(Discriminator, self).__init__()
        assert mode == 2 or mode == 3 or mode == 4
        self.device = device

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.BN1 = nn.BatchNorm2d(32)
        self.convact1 = nn.LeakyReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(mode, stride=mode, ceil_mode=True)  # 128

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.BN2 = nn.BatchNorm2d(64)
        self.convact2 = nn.LeakyReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 64

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.BN3 = nn.BatchNorm2d(128)
        self.convact3 = nn.LeakyReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 32

        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.BN4 = nn.BatchNorm2d(128)
        self.convact4 = nn.LeakyReLU(inplace=True)
        self.pool4 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 16

        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.BN5 = nn.BatchNorm2d(256)
        self.convact5 = nn.LeakyReLU(inplace=True)
        self.pool5 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 8

        self.conv6 = nn.Conv2d(256, 256, 3, padding=1)
        self.BN6 = nn.BatchNorm2d(256)
        self.convact6 = nn.LeakyReLU(inplace=True)
        self.pool6 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 4

        self.conv7 = nn.Conv2d(256, 512, 3, padding=1)
        self.BN7 = nn.BatchNorm2d(512)
        self.convact7 = nn.LeakyReLU(inplace=True)
        self.pool7 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 2

        self.conv8 = nn.Conv2d(512, 512, 3, padding=1)
        self.BN8 = nn.BatchNorm2d(512)
        self.convact8 = nn.LeakyReLU(inplace=True)
        self.pool8 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 1

        self.linear = nn.Linear(512, 1)
        self.lact1 = nn.Sigmoid()

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):

        x1 = self.conv1(x)
        x = self.convact1(self.BN1(x1))
        x = self.pool1(x)

        x2 = self.conv2(x)
        x = self.convact2(self.BN2(x2))
        x = self.pool2(x)

        x3 = self.conv3(x)
        x = self.convact3(self.BN3(x3))
        x = self.pool3(x)

        x4 = self.conv4(x)
        x = self.convact4(self.BN4(x4))
        x = self.pool4(x)

        x5 = self.conv5(x)
        x = self.convact5(self.BN5(x5))
        x = self.pool5(x)

        x6 = self.conv6(x)
        x = self.convact6(self.BN6(x6))
        x = self.pool6(x)

        x7 = self.conv7(x)
        x = self.convact7(self.BN7(x7))
        x = self.pool7(x)

        x8 = self.conv8(x)
        x = self.convact8(self.BN8(x8))
        x = self.pool8(x)

        x = x.view(x.shape[0], -1)

        y = self.lact1(self.linear(x))

        return y, [x1, x2, x3, x4, x5, x6, x7, x8]

class DCNet(nn.Module):
    """
    feature extract network
    """

    def __init__(self, device, pretrain=True):
        super(DCNet, self).__init__()
        self.device = device
        self.fNum = 32
        self.bNum = 6
        self.BlockNum = 3
        self.deep = 4

        for X in ['X1']:
            for i in range(self.BlockNum):
                for j in range(self.bNum):
                    if j != 0:
                        self.add_module(X + 'BottleNorm_{}_{}'.format(i + 1, j + 1),
                                        nn.BatchNorm2d(self.fNum * (j + 1)))
                        self.add_module(X + 'BottleAct_{}_{}'.format(i + 1, j + 1),
                                        nn.LeakyReLU(inplace=True))
                        self.add_module(X + 'Bottle_{}_{}'.format(i + 1, j + 1),
                                        nn.Conv2d(self.fNum * (j + 1), self.fNum, 1))
                    self.add_module(X + 'DenseNorm_{}_{}'.format(i + 1, j + 1), nn.BatchNorm2d(self.fNum))
                    self.add_module(X + 'DenseAct_{}_{}'.format(i + 1, j + 1), nn.LeakyReLU(inplace=True))
                    self.add_module(X + 'Dense_{}_{}'.format(i + 1, j + 1),
                                    nn.Conv2d(self.fNum, self.fNum, 3, padding=1))

        for i in range(self.BlockNum+1):
            if i != 0:
                self.add_module('BottleNorm{}'.format(i),
                                nn.BatchNorm2d(self.fNum * (i + 1)))
                self.add_module('BottleAct{}'.format(i),
                                nn.LeakyReLU(inplace=True))
                self.add_module('Bottle{}'.format(i),
                                nn.Conv2d(self.fNum * (i + 1), self.fNum, 1))
                self.add_module('ConvNorm{}'.format(i),
                                nn.BatchNorm2d(self.fNum))
                self.add_module('ConvAct{}'.format(i),
                                nn.LeakyReLU(inplace=True))
            self.add_module('Conv{}'.format(i),
                            nn.Conv2d(1 if i == 0 else self.fNum, self.fNum, 3, padding=1))

        self.superNorm = nn.BatchNorm2d(self.fNum)
        self.superAct = nn.LeakyReLU(inplace=True)
        for i in [2, 3, 4]:
            self.add_module('SuperConvX{}'.format(i),
                            nn.Conv2d(self.fNum, i**2, 3, padding=1))
            self.add_module('SuperPoolX{}'.format(i),
                            nn.PixelShuffle(i))
            self.add_module('SuperActX{}'.format(i),
                            nn.Sigmoid())

        if pretrain:
            self._pretrain_weights()
        else:
            self._initialize_weights()

    def _pretrain_weights(self):
        pretrained_model = torch.load('./models/Gbaby_pretrain.pth')
        pretrained_dict = pretrained_model.state_dict()
        model_dict = self.state_dict()

        # 1. filter out unnecessary keys
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        # 2. overwrite entries in the existing state dict
        model_dict.update(pretrained_dict)
        # 3. load the new state dict
        self.load_state_dict(model_dict)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def _add_conv(self, x, i):
        if i != 0:
            BottleNorm = getattr(self, 'BottleNorm{}'.format(i))
            BottleAct = getattr(self, 'BottleAct{}'.format(i))
            Bottle = getattr(self, 'Bottle{}'.format(i))
            ConvNorm = getattr(self, 'ConvNorm{}'.format(i))
            ConvAct = getattr(self, 'ConvAct{}'.format(i))
            x = ConvAct(ConvNorm(Bottle(BottleAct(BottleNorm(x)))))
        Conv = getattr(self, 'Conv{}'.format(i))

        return Conv(x)

    def _dense_block(self, x, i, X):

        DenseNorm = getattr(self, X + 'DenseNorm_{}_1'.format(i))
        DenseAct = getattr(self, X + 'DenseAct_{}_1'.format(i))
        Dense = getattr(self, X + 'Dense_{}_1'.format(i))
        DenseNet = Dense(DenseAct(DenseNorm(x)))
        if self.bNum == 1:
            return DenseNet
        for j in range(2, self.bNum + 1):
            DenseNet = torch.cat((DenseNet, x), dim=1)
            BottleNorm = getattr(self, X + 'BottleNorm_{}_{}'.format(i, j))
            BottleAct = getattr(self, X + 'BottleAct_{}_{}'.format(i, j))
            Bottle = getattr(self, X + 'Bottle_{}_{}'.format(i, j))
            DenseNorm = getattr(self, X + 'DenseNorm_{}_{}'.format(i, j))
            DenseAct = getattr(self, X + 'DenseAct_{}_{}'.format(i, j))
            Dense = getattr(self, X + 'Dense_{}_{}'.format(i, j))
            x = Dense(DenseAct(DenseNorm(Bottle(BottleAct(BottleNorm(DenseNet))))))
        return x

    def ConvsX1(self, x):

        xCat = self._add_conv(x, 0)
        for i in range(1, self.BlockNum + 1):
            x = self._dense_block(xCat if i == 1 else x,
                                  i, 'X1')
            xCat = torch.cat((xCat, x), dim=1)
            x = self._add_conv(xCat, i)
        x = self.superAct(self.superNorm(x))

        return x

    def super2(self, x):

        x = self.SuperActX2(self.SuperPoolX2(self.SuperConvX2(x)))

        return x

    def super3(self, x):

        x = self.SuperActX3(self.SuperPoolX3(self.SuperConvX3(x)))

        return x

    def super4(self, x):

        x = self.SuperActX4(self.SuperPoolX4(self.SuperConvX4(x)))

        return x

    def forward(self, x):

        x = self.ConvsX1(x)

        x2 = self.super2(x)
        x3 = self.super3(x)
        x4 = self.super4(x)

        return x2, x3, x4

class SRNet(nn.Module):
    """
    feature extract network
    """

    def __init__(self, device, pretrain=True):
        super(SRNet, self).__init__()
        self.device = device
        self.fNum = 32
        self.bNum = 6
        self.BlockNum = 3
        self.deep = 4

        for i in range(self.BlockNum+1):
            self.add_module('Conv{}'.format(i),
                            nn.Conv2d(1 if i == 0 else self.fNum, self.fNum, 3, padding=1))
            self.add_module('ConvNorm{}'.format(i),
                            nn.BatchNorm2d(self.fNum))
            self.add_module('ConvAct{}'.format(i),
                            nn.LeakyReLU(inplace=True))
        for i in [2, 3, 4]:
            self.add_module('SuperConvX{}'.format(i),
                            nn.Conv2d(self.fNum, i**2, 3, padding=1))
            self.add_module('SuperPoolX{}'.format(i),
                            nn.PixelShuffle(i))
            self.add_module('SuperActX{}'.format(i),
                            nn.Sigmoid())

        if pretrain:
            self._pretrain_weights()
        else:
            self._initialize_weights()

    def _pretrain_weights(self):
        pretrained_model = torch.load('./models/Gbaby_pretrain.pth')
        pretrained_dict = pretrained_model.state_dict()
        model_dict = self.state_dict()

        # 1. filter out unnecessary keys
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        # 2. overwrite entries in the existing state dict
        model_dict.update(pretrained_dict)
        # 3. load the new state dict
        self.load_state_dict(model_dict)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def ConvsX1(self, x):

        for i in range(self.BlockNum+1):
            Conv = getattr(self, 'Conv{}'.format(i))
            ConvNorm = getattr(self, 'ConvNorm{}'.format(i))
            ConvAct = getattr(self, 'ConvAct{}'.format(i))
            x = ConvAct(ConvNorm(Conv(x)))

        return x

    def super2(self, x):

        x = self.SuperActX2(self.SuperPoolX2(self.SuperConvX2(x)))

        return x

    def super3(self, x):

        x = self.SuperActX3(self.SuperPoolX3(self.SuperConvX3(x)))

        return x

    def super4(self, x):

        x = self.SuperActX4(self.SuperPoolX4(self.SuperConvX4(x)))

        return x

    def forward(self, x):

        x = self.ConvsX1(x)

        x2 = self.super2(x)
        x3 = self.super3(x)
        x4 = self.super4(x)

        return x2, x3, x4