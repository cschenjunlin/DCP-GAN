import argparse, os, sys, subprocess
from tqdm import tqdm
from glob import glob
from os.path import *
import importlib

import numpy as np
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image
import pickle as pkl
import platform
import time

from models import *
from dataloader import *
from logger import Logger
from tools import IteratorTimer
from LossFunction import *
import math

system = platform.system()
# print(system)

def init_config():
    """
    INITALIZE  EVERYTHING (Argument Parser, Logging, GPU)
    """
    parser = argparse.ArgumentParser(description='Deep Learning of Graph matching')

    # dataset
    if system == 'Windows':
        parser.add_argument('--data_path', type=str, default='E:/super_data_1000/',
                            help='Path to dataset root directory')
    else:
        parser.add_argument('--data_path', type=str, default='../super_data_1000/',
                            help='Path to dataset root directory')

    parser.add_argument('--seed', type=int, default=23, metavar='S', help='random seed')
    parser.add_argument('--number_workers', '-nw', '--num_workers', type=int, default=8)
    parser.add_argument('--number_gpus', '-ng', type=int, default=1, help='number of GPUs to use')
    parser.add_argument('--cuda', action='store_true', default=True, help='Use GPU')
    parser.add_argument('--batch_size', '-bs', type=int, default=8, help='batch size')
    parser.add_argument('--epochs', type=int, default=30, help='epochs')
    parser.add_argument('--eval', action='store_true', default=False, help='Perform Inference')
    parser.add_argument('--iter_G', type=int, default=4, help='G iteration times')
    parser.add_argument('--iter_D', type=int, default=1, help='D iteration times')


    args = parser.parse_args()
    args.cuda = torch.cuda.is_available()

    save_dir = "models/"
    log_dir = "logs/"

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    args.Gsave_path = os.path.join(save_dir, 'Gtest.pth')
    args.D2save_path = os.path.join(save_dir, 'D2.pth')
    args.D3save_path = os.path.join(save_dir, 'D3.pth')
    args.D4save_path = os.path.join(save_dir, 'D4.pth')

    args.log_path = os.path.join(log_dir, "Gtest.log")
    print("log path", args.log_path)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True

    args.effective_number_workers = args.number_workers * args.number_gpus
    args.device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    return args

def test(args, epoch, model, data_loader, loss_function):
    """
    TESTING PROCEDURE

    Parameters:
    -----------
        - args: various arguments
        - epoch: number of epochs 
        - model: specified model to test
        - data_loader: specified test data_loader

    Returns:
    --------
        - average_loss: average loss per batch
        - pck: Percentage of Correct Keypoints metric

    """

    total_loss = 0
    total_G_loss = 0
    total_ssim2 = 0
    total_psnr2 = 0
    total_ssim3 = 0
    total_psnr3 = 0
    total_ssim4 = 0
    total_psnr4 = 0

    [G, D2, D3, D4] = model
    G.eval()
    D2.eval()
    D3.eval()
    D4.eval()
    title = 'Validating Epoch {}'.format(epoch)
    progress = tqdm(IteratorTimer(data_loader), ncols=120, total=len(data_loader), smoothing=.9, miniters=1, leave=True, desc=title)

    sys.stdout.flush()
    with torch.no_grad():
        for batch_idx, (x1, t2, t3, t4) in enumerate(progress):

            x2, x3, x4 = G(x1.to(args.device))
            x2_D, feaX2 = D2(x2)
            t2_D, feaT2 = D2(t2.to(args.device))
            x3_D, feaX3 = D3(x3)
            t3_D, feaT3 = D3(t3.to(args.device))
            x4_D, feaX4 = D4(x4)
            t4_D, feaT4 = D4(t4.to(args.device))

            BCE2 = ((loss_function[2][0](x2_D, torch.zeros_like(x2_D)) +
                     loss_function[2][0](t2_D, torch.ones_like(t2_D)) +
                     loss_function[3][0](feaX2, feaT2, 1) * 2) / 2.0).item()
            SSIM2 = 1 - loss_function[0][0](x2, t2.to(args.device)).item()
            MSE2 = loss_function[1][0](x2, t2.to(args.device)).item()
            PSNR2 = 20 * math.log10(255.0 / math.sqrt(MSE2))

            BCE3 = ((loss_function[2][0](x3_D, torch.zeros_like(x3_D)) +
                     loss_function[2][0](t3_D, torch.ones_like(t3_D)) +
                     loss_function[3][0](feaX3, feaT3, 1) * 2) / 2.0).item()
            SSIM3 = 1 - loss_function[0][1](x3, t3.to(args.device)).item()
            MSE3 = loss_function[1][0](x3, t3.to(args.device)).item()
            PSNR3 = 20 * math.log10(255.0 / math.sqrt(MSE3))

            BCE4 = ((loss_function[2][0](x4_D, torch.zeros_like(x4_D)) +
                     loss_function[2][0](t4_D, torch.ones_like(t4_D)) +
                     loss_function[3][0](feaX4, feaT4, 1) * 2) / 2.0).item()
            SSIM4 = 1 - loss_function[0][2](x4, t4.to(args.device)).item()
            MSE4 = loss_function[1][0](x4, t4.to(args.device)).item()
            PSNR4 = 20 * math.log10(255.0 / math.sqrt(MSE4))

            G_loss = (3 - SSIM2 - SSIM3 - SSIM4) * loss_function[0][-1] + (MSE2 + MSE3 + MSE4) * loss_function[1][-1]
            D_loss = (BCE2 + BCE3 + BCE4) * loss_function[2][-1]

            total_loss += G_loss + D_loss
            total_G_loss += G_loss
            total_ssim2 += SSIM2
            total_ssim3 += SSIM3
            total_ssim4 += SSIM4
            total_ssim = (total_ssim2 + total_ssim3 + total_ssim4) / 3.0
            total_psnr2 += PSNR2
            total_psnr3 += PSNR3
            total_psnr4 += PSNR4
            total_psnr = (total_psnr2 + total_psnr3 + total_psnr4) / 3.0

            title = '{} Epoch {}'.format('Validating', epoch)

            progress.set_description(title + '\tAve Loss:' + '{:.6f}'.format(total_G_loss / float(batch_idx + 1)) +
                                     ' Ave SSIM:' + '{:.4f}'.format(total_ssim / float(batch_idx + 1)) +
                                     ' Ave PSNR:' + '{:.4f}'.format(total_psnr / float(batch_idx + 1)) + '\t')
            sys.stdout.flush()

    print('SSIM2:{:.4f}, SSIM3:{:.4f}, SSIM4:{:.4f}'.format(total_ssim2 / float(batch_idx + 1),
                                                            total_ssim3 / float(batch_idx + 1),
                                                            total_ssim4 / float(batch_idx + 1)))
    print('PSNR2:{:.4f}, PSNR3:{:.4f}, PSNR4:{:.4f}'.format(total_psnr2 / float(batch_idx + 1),
                                                            total_psnr3 / float(batch_idx + 1),
                                                            total_psnr4 / float(batch_idx + 1)))

    progress.close()
    print(title + ' Ave Loss:{:.6f}'.format(total_G_loss / float(batch_idx + 1)))

    return total_G_loss / float(batch_idx + 1)

def train_eval(args, epoch, model, data_loaders, optimizer, loss_function, loss_best):
    """
    TRAINING PROCEDURE

     Parameters:
    -----------
        - args: various arguments
        - epoch: number of epochs
        - model: specified model to test
        - data_loader: specified train data_loader
        - optimizer: specified optimizer to use

    Returns:
    --------
        - average_loss: average loss per batch

    """

    [G, D2, D3, D4] = model
    [optimizerG, optimizerD2, optimizerD3, optimizerD4] = optimizer
    [train_loader, val_loader] = data_loaders

    lossG = 0
    lossD = 0

    print('Training Epoch {}/{}'.format(epoch, args.epochs))

    ##########################################################
    #                      Discriminator
    ##########################################################
    for d in range(args.iter_D):

        G.train()
        D2.train()
        D3.train()
        D4.train()

        for p in D2.parameters():
            p.requires_grad = True
        for p in D3.parameters():
            p.requires_grad = True
        for p in D4.parameters():
            p.requires_grad = True
        for p in G.parameters():
            p.requires_grad = False

        statistics = []
        total_loss = 0

        title = 'Discriminator iter {}'.format(d + 1)
        progress = tqdm(IteratorTimer(train_loader), ncols=120, total=len(train_loader), smoothing=.9, miniters=1,
                        leave=True, desc=title)

        sys.stdout.flush()

        for batch_idx, (x1, t2, t3, t4) in enumerate(progress):
            # data, target = data.to(args.device), target.to(args.device)
            # data[(3,4,4),(3,4,4)] target(16,2)
            optimizerD2.zero_grad()
            optimizerD3.zero_grad()
            optimizerD4.zero_grad()
            x2, x3, x4 = G(x1.to(args.device))  # torch.randn(target2.shape).to(args.device), torch.randn(target3.shape).to(args.device)
            x2_D, feaX2 = D2(x2)
            t2_D, feaT2 = D2(t2.to(args.device))
            x3_D, feaX3 = D3(x3)
            t3_D, feaT3 = D3(t3.to(args.device))
            x4_D, feaX4 = D4(x4)
            t4_D, feaT4 = D4(t4.to(args.device))

            loss2 = (
                            loss_function[2][0](x2_D, torch.zeros_like(x2_D)) +
                            loss_function[2][0](t2_D, torch.ones_like(t2_D)) +
                            loss_function[3][0](feaX2, feaT2, 1) * 2
                    ) / 2.0
            loss3 = (
                            loss_function[2][0](x3_D, torch.zeros_like(x3_D)) +
                            loss_function[2][0](t3_D, torch.ones_like(t3_D)) +
                            loss_function[3][0](feaX3, feaT3, 1) * 2
                    ) / 2.0
            loss4 = (
                            loss_function[2][0](x4_D, torch.zeros_like(x4_D)) +
                            loss_function[2][0](t4_D, torch.ones_like(t4_D)) +
                            loss_function[3][0](feaX4, feaT4, 1) * 2
                    ) / 2.0

            loss2.backward()
            optimizerD2.step()
            loss3.backward()
            optimizerD3.step()
            loss4.backward()
            optimizerD4.step()
            total_loss += loss2.item() + loss3.item() + loss4.item()
            assert not np.isnan(total_loss)

            statistics.append(loss2.item() + loss3.item() + loss4.item())
            title = '{} iter {}'.format('Discriminator', d + 1)

            progress.set_description(title + '\tAve Loss:' + '{:.6f}'.format(
                total_loss / float(batch_idx + 1)) + '   Loss:' + '{:.6f}'.format(statistics[-1]) + '      \t')
            sys.stdout.flush()

        progress.close()
        print(title + ' Ave Loss:{:.6f}'.format(total_loss / float(batch_idx + 1)))
        lossD += total_loss

    ##########################################################
    #                      Generator
    ##########################################################
    for g in range(args.iter_G):

        G.train()
        D2.train()
        D3.train()
        D4.train()

        for p in D2.parameters():
            p.requires_grad = False
        for p in D3.parameters():
            p.requires_grad = False
        for p in D4.parameters():
            p.requires_grad = False
        for p in G.parameters():
            p.requires_grad = True

        statistics = []
        total_loss = 0

        title = 'Generator iter {}'.format(g + 1)
        progress = tqdm(IteratorTimer(train_loader), ncols=120, total=len(train_loader), smoothing=.9, miniters=1,
                        leave=True, desc=title)

        sys.stdout.flush()

        for batch_idx, (x1, t2, t3, t4) in enumerate(progress):
            # data, target = data.to(args.device), target.to(args.device)
            # data[(3,4,4),(3,4,4)] target(16,2)
            optimizerG.zero_grad()
            x2, x3, x4 = G(x1.to(args.device))
            x2_D, feaX2 = D2(x2)
            t2_D, feaT2 = D2(t2.to(args.device))
            x3_D, feaX3 = D3(x3)
            t3_D, feaT3 = D3(t3.to(args.device))
            x4_D, feaX4 = D4(x4)
            t4_D, feaT4 = D4(t4.to(args.device))

            loss = loss_function[0][0](x2, t2.to(args.device)) * loss_function[0][-1]
            loss += loss_function[1][0](x2, t2.to(args.device)) * loss_function[1][-1]
            loss += loss_function[2][0](x2_D, torch.ones_like(x2_D)) * loss_function[2][-1]
            loss += loss_function[3][0](feaX2, feaT2, 0) * loss_function[3][-1]

            loss += loss_function[0][1](x3, t3.to(args.device)) * loss_function[0][-1]
            loss += loss_function[1][0](x3, t3.to(args.device)) * loss_function[1][-1]
            loss += loss_function[2][0](x3_D, torch.ones_like(x3_D)) * loss_function[2][-1]
            loss += loss_function[3][0](feaX3, feaT3, 0) * loss_function[3][-1]

            loss += loss_function[0][2](x4, t4.to(args.device)) * loss_function[0][-1]
            loss += loss_function[1][0](x4, t4.to(args.device)) * loss_function[1][-1]
            loss += loss_function[2][0](x4_D, torch.ones_like(x4_D)) * loss_function[2][-1]
            loss += loss_function[3][0](feaX4, feaT4, 0) * loss_function[3][-1]

            loss.backward()
            optimizerG.step()
            total_loss += loss.item()
            assert not np.isnan(total_loss)

            statistics.append(loss.item())
            title = '{} iter {}'.format('Generator', g + 1)

            progress.set_description(title + '\tAve Loss:' + '{:.6f}'.format(
                total_loss / float(batch_idx + 1)) + '   Loss:' + '{:.6f}'.format(statistics[-1]) + '      \t')
            sys.stdout.flush()

        progress.close()
        print(title + ' Ave Loss:{:.6f}'.format(total_loss / float(batch_idx + 1)))
        lossG += total_loss

        lossV = test(args, g+1, model, val_loader, loss_function)
        if lossV < loss_best:
            loss_best = lossV
            # torch.save(model[0], args.Gsave_path)
            # torch.save(model[1], args.D2save_path)
            # torch.save(model[2], args.D3save_path)
            # torch.save(model[3], args.D4save_path)
            # print('save model')
    # torch.save(model[0], args.Gsave_path)
    # print('save model to ' + args.Gsave_path)

    return lossG / args.iter_G, lossD / args.iter_D, loss_best

# ====================================================================================================================================
# MAIN PROCEDURE
# =========================

if __name__ == '__main__':
    args = init_config()
    if not args.eval:
        sys.stdout = Logger(args.log_path)

    gpuargs = {'num_workers': args.effective_number_workers,
               'pin_memory': True,
               'drop_last' : True} if args.cuda else {}

    train_dataset = MatchData(args.data_path, train=True)
    val_dataset = MatchData(args.data_path, train=False)
    # Create Traiing and Validation data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size*torch.cuda.device_count(), shuffle=True, **gpuargs)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size*torch.cuda.device_count(), shuffle=False, **gpuargs)

    # Load VGG graph matching model
    G = Generator(args.device, pretrain=True)
    D2 = Discriminator(args.device, 2)
    D3 = Discriminator(args.device, 3)
    D4 = Discriminator(args.device, 4)

    # Setup GPU use
    if torch.cuda.device_count() > 1 and args.number_gpus > 1:
        G = nn.DataParallel(G)
        D2 = nn.DataParallel(D2)
        D3 = nn.DataParallel(D3)
        D4 = nn.DataParallel(D4)
    print("Using", torch.cuda.device_count(), "GPUs!")
    G = G.to(args.device)
    D2 = D2.to(args.device)
    D3 = D3.to(args.device)
    D4 = D4.to(args.device)

    lr = 2e-4
    optimizerG = optim.Adam(G.parameters(), lr=lr)
    optimizerD2 = optim.Adam(D2.parameters(), lr=lr)
    optimizerD3 = optim.Adam(D3.parameters(), lr=lr)
    optimizerD4 = optim.Adam(D4.parameters(), lr=lr)
    loss_function = [[SSIM(window_size=8), SSIM(window_size=12), SSIM(window_size=16), 1e-2],
                     [nn.MSELoss(), 1], [nn.BCELoss(), 1e-3], [FeaSim(), 1e-3]]
    model = [G, D2, D3, D4]
    optimizer = [optimizerG, optimizerD2, optimizerD3, optimizerD4]
    best_acc = 0.
    best_loss = 999.9
    count = 0
    lr_flag = 0
    save_epoch = 0
    down_count = 0

    # Perform specified trainings epochs
    for i in range(1, args.epochs+1):
        lossG, lossD, lossV = train_eval(args, i, model, [train_loader, val_loader], optimizer, loss_function, best_loss)
        torch.save(G, args.Gsave_path[:-4] + '_{}.pth'.format(i+10))
        if lossV < best_loss:
            count = 0
            best_loss = lossV
            save_epoch = i
            # if lr_flag == 1:
            #     lr = lr*10
            #     optimizer = optim.Adam(model.parameters(), lr=lr)
            #     lr_flag = 0
            #     down_count = 0
            #     print('lr_back')
        else:
            count += 1
        print(best_loss, lossV, count)
        if count >= 5 or i == 2:
            lr = lr / 10.
            print('lr_down', lr)
            count = 0
            for o in range(len(model)):
                optimizer[o] = optim.Adam(model[o].parameters(), lr=lr)
            lr_flag = 1
            down_count += 1
            # if down_count >= 2:
            #     break
    print('save epoch:', save_epoch, 'best loss:', best_loss)

