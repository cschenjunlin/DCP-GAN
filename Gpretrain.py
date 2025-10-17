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
from LossFunction import SSIM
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
        parser.add_argument('--data_path', type=str, default='E:/super_data_1000/', help='Path to dataset root directory')
    else:
        parser.add_argument('--data_path', type=str, default='../super_data_1000/', help='Path to dataset root directory')

    parser.add_argument('--seed', type=int, default=23, metavar='S', help='random seed')
    parser.add_argument('--number_workers', '-nw', '--num_workers', type=int, default=8)
    parser.add_argument('--number_gpus', '-ng', type=int, default=1, help='number of GPUs to use')
    parser.add_argument('--cuda', action='store_true', default=True, help='Use GPU')
    parser.add_argument('--batch_size', '-bs', type=int, default=8, help='batch size')
    parser.add_argument('--epochs', type=int, default=50, help='epochs')
    parser.add_argument('--eval', action='store_true', default=False, help='Perform Inference')


    args = parser.parse_args()
    args.cuda = torch.cuda.is_available()

    save_dir = "models/"
    log_dir = "logs/"

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    id_ = "seed-%d" % args.seed

    save_path = os.path.join(save_dir, 'G04re_pretrain.pth')

    args.save_path = save_path

    args.log_path = os.path.join(log_dir, "G04re_pretrain.log")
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
    total_ssim = 0
    total_psnr = 0

    total_ssim2 = 0
    total_psnr2 = 0
    total_ssim3 = 0
    total_psnr3 = 0
    total_ssim4 = 0
    total_psnr4 = 0

    model.eval()
    title = 'Validating Epoch {}'.format(epoch)
    progress = tqdm(IteratorTimer(data_loader), ncols=120, total=len(data_loader), smoothing=.9, miniters=1, leave=True, desc=title)

    sys.stdout.flush()
    with torch.no_grad():
        for batch_idx, (x1, t2, t3, t4) in enumerate(progress):

            x2, x3, x4 = model(x1.to(args.device))
            ssim2 = 1 - loss_function[0][0](x2, t2.to(args.device)).item()
            ssim3 = 1 - loss_function[0][1](x3, t3.to(args.device)).item()
            ssim4 = 1 - loss_function[0][2](x4, t4.to(args.device)).item()
            mse2 = loss_function[1][0](x2, t2.to(args.device)).item()
            mse3 = loss_function[1][0](x3, t3.to(args.device)).item()
            mse4 = loss_function[1][0](x4, t4.to(args.device)).item()
            pnsr2 = 20 * math.log10(255.0 / math.sqrt(mse2))
            pnsr3 = 20 * math.log10(255.0 / math.sqrt(mse3))
            pnsr4 = 20 * math.log10(255.0 / math.sqrt(mse4))
            total_loss += (3 - ssim2 - ssim3 - ssim4) * loss_function[0][-1] + (mse2 + mse3 + mse4) * loss_function[1][-1]
            total_ssim2 += ssim2
            total_ssim3 += ssim3
            total_ssim4 += ssim4
            total_ssim = (total_ssim2 + total_ssim3 + total_ssim4) / 3.0
            total_psnr2 += pnsr2
            total_psnr3 += pnsr3
            total_psnr4 += pnsr4
            total_psnr = (total_psnr2 + total_psnr3 + total_psnr4) / 3.0

            title = '{} Epoch {}/{}'.format('Validating', epoch, args.epochs)

            progress.set_description(title + '\tAve Loss:' + '{:.6f}'.format(total_loss / float(batch_idx + 1)) +
                                     ' Ave SSIM:' + '{:.4f}'.format(total_ssim / float(batch_idx + 1)) +
                                     ' Ave PSNR:' + '{:.4f}\t'.format(total_psnr / float(batch_idx + 1)))
            sys.stdout.flush()
    print(title + ' Ave Loss:{:.6f}'.format(total_loss / float(batch_idx + 1)))
    print('SSIM2:{:.4f}, SSIM3:{:.4f}, SSIM4:{:.4f}'.format(total_ssim2 / float(batch_idx + 1),
                                                            total_ssim3 / float(batch_idx + 1),
                                                            total_ssim4 / float(batch_idx + 1)))
    print('PSNR2:{:.4f}, PSNR3:{:.4f}, PSNR4:{:.4f}'.format(total_psnr2 / float(batch_idx + 1),
                                                            total_psnr3 / float(batch_idx + 1),
                                                            total_psnr4 / float(batch_idx + 1)))

    progress.close()

    return total_loss / float(batch_idx + 1)


def train(args, epoch, model, data_loader, optimizer, loss_function):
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
    
    statistics = []
    total_loss = 0

    model.train()
    title = 'Training Epoch {}'.format(epoch)
    progress = tqdm(IteratorTimer(data_loader), ncols=120, total=len(data_loader), smoothing=.9, miniters=1, leave=True, desc=title)

    sys.stdout.flush()

    for batch_idx, (x1, t2, t3, t4) in enumerate(progress):

        optimizer.zero_grad()
        x2, x3, x4 = model(x1.to(args.device))
        loss = torch.zeros((1,), device=args.device)

        loss += loss_function[0][0](x2, t2.to(args.device)) * loss_function[0][-1]
        loss += loss_function[0][1](x3, t3.to(args.device)) * loss_function[0][-1]
        loss += loss_function[0][2](x4, t4.to(args.device)) * loss_function[0][-1]

        loss += loss_function[1][0](x2, t2.to(args.device)) * loss_function[1][-1]
        loss += loss_function[1][0](x3, t3.to(args.device)) * loss_function[1][-1]
        loss += loss_function[1][0](x4, t4.to(args.device)) * loss_function[1][-1]

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        assert not np.isnan(total_loss)
        
        statistics.append(loss.item())
        title = '{} Epoch {}/{}'.format('Training', epoch, args.epochs)

        progress.set_description(title + '\tAve Loss:{:.6f}'.format(total_loss / float(batch_idx + 1)) + ' Loss:{:.6f}\t'.format(statistics[-1]))
        sys.stdout.flush()


    progress.close()

    print(title + ' Ave Loss:{:.6f}'.format(total_loss / float(batch_idx + 1)))

    return total_loss / float(batch_idx + 1)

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
    model = Generator(args.device, pretrain=False)

    # Setup GPU use
    if torch.cuda.device_count() > 1 and args.number_gpus > 1:
        model = nn.DataParallel(model)
    print("Using", torch.cuda.device_count(), "GPUs!")
    model = model.to(args.device)
    
    lr = 1e-3
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_function = [[SSIM(window_size=8), SSIM(window_size=12), SSIM(window_size=16), 1e-2], [nn.MSELoss(), 1]]
    best_acc = 0.
    best_loss = 999.9
    count = 0
    lr_flag = 0
    save_epoch = 0
    down_count = 0

    # Perform specified trainings epochs
    for i in range(1, args.epochs+1):
        loss = train(args, i, model, train_loader, optimizer, loss_function)
        loss = test(args, i, model, val_loader, loss_function)
        torch.save(model, args.save_path[:-4] + '_{}.pth'.format(i))
        if loss < best_loss:
            count = 0
            best_loss = loss
            # torch.save(model, args.save_path)
            save_epoch = i
            # if lr_flag == 1:
            #     lr = lr*10
            #     optimizer = optim.Adam(model.parameters(), lr=lr)
            #     lr_flag = 0
            #     down_count = 0
            #     print('lr_back')
        else:
            count += 1
        print(best_loss, loss, count)
        if count >= 5:
            lr = lr / 10.
            print('lr_down', lr)
            count = 0
            optimizer = optim.Adam(model.parameters(), lr=lr)
            lr_flag = 1
            down_count += 1
            # if down_count >= 2:
            #     break
    print('save epoch:', save_epoch, 'best loss:', best_loss)

