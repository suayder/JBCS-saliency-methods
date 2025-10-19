import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import time
import glob
import argparse
import pickle

import json
from datetime import datetime

import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms, utils

from tqdm import tqdm

from dataloader import *
from loss import *
from model import *
from utils import *

parser = argparse.ArgumentParser()
parser.add_argument('--no_epochs',default=100, type=int)
parser.add_argument('--lr',default=1e-3, type=float)
parser.add_argument('--kldiv',default=True, type=bool)
parser.add_argument('--cc',default=False, type=bool)
parser.add_argument('--nss',default=False, type=bool)
parser.add_argument('--sim',default=False, type=bool)
parser.add_argument('--nss_emlnet',default=False, type=bool)
parser.add_argument('--nss_norm',default=False, type=bool)
parser.add_argument('--l1',default=False, type=bool)
parser.add_argument('--lr_sched',default=True, type=bool)
parser.add_argument('--optim',default="Adam", type=str)

parser.add_argument('--kldiv_coeff',default=1.0, type=float)
parser.add_argument('--cc_coeff',default=-1.0, type=float)
parser.add_argument('--sim_coeff',default=-1.0, type=float)
parser.add_argument('--nss_coeff',default=1.0, type=float)
parser.add_argument('--nss_emlnet_coeff',default=1.0, type=float)
parser.add_argument('--nss_norm_coeff',default=1.0, type=float)
parser.add_argument('--l1_coeff',default=1.0, type=float)

parser.add_argument('--batch_size',default=2, type=int)
parser.add_argument('--no_workers',default=4, type=int)
parser.add_argument('--model_val_path',default="/scratch/suayder/distilation/vinet_nodiltil/exp2_train1sample.pt", type=str)
parser.add_argument('--clip_size',default=32, type=int)
parser.add_argument('--nhead',default=4, type=int)
parser.add_argument('--num_encoder_layers',default=3, type=int)
parser.add_argument('--num_decoder_layers',default=3, type=int)
parser.add_argument('--transformer_in_channel',default=32, type=int)
parser.add_argument('--train_path_data',default="/scratch/suayder/urbanaccess_dhf1_vcentered/val/", type=str)
parser.add_argument('--val_path_data',default="/scratch/suayder/urbanaccess_dhf1_vcentered/val/", type=str)
parser.add_argument('--decoder_upsample',default=1, type=int)
parser.add_argument('--frame_no',default="last", type=str)
parser.add_argument('--load_weight',default="None")#"saved_models/ViNet_DHF1K.pt", type=str)
parser.add_argument('--num_hier',default=3, type=int)
parser.add_argument('--alternate',default=1, type=int)
parser.add_argument('--spatial_dim',default=-1, type=int)
parser.add_argument('--split',default=-1, type=int)
parser.add_argument('--use_transformer',default=False, type=bool)
parser.add_argument('--use_vox',default=False, type=bool)

args = parser.parse_args()
print(args)

### save parameters ######

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs("experiment_logs", exist_ok=True)
param_file = os.path.join("experiment_logs", f"params_{timestamp}.json")

with open(param_file, 'w') as f:
    json.dump(vars(args), f, indent=4)
#######################################

model = VideoSaliencyModel(
    use_upsample=bool(args.decoder_upsample),
    num_hier=args.num_hier,
    num_clips=args.clip_size
)

np.random.seed(0)
torch.manual_seed(0)

# for (name, param) in model.named_parameters():
#     if param.requires_grad:
#         print(name, param.size())


train_dataset = DHF1KDataset(args.train_path_data, args.clip_size, mode="train", alternate=args.alternate)
val_dataset = DHF1KDataset(args.val_path_data, args.clip_size, mode="val", alternate=args.alternate)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.no_workers)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=args.no_workers)


if args.load_weight!="None":
    print("Loading weights: ",args.load_weight)
    
    model.load_state_dict(torch.load(args.load_weight))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.device_count() > 1:
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    model = nn.DataParallel(model)
model.to(device)

for name, param in model.named_parameters():
    if param.requires_grad:
        print(f'{name} requires grad')
    else:
        print(f'{name} no requires grad')
# for param in model.backbone.parameters():
#     param.requires_grad = False

# different learning rate for backbone and decoder
# params = [{'params': list(filter(lambda p: p.requires_grad, model.backbone.parameters())), 'lr': args.lr/1000},
#           {'params': list(filter(lambda p: p.requires_grad, model.decoder.parameters())), 'lr': args.lr}]
# params = [{'params': list(filter(lambda p: p.requires_grad, model.decoder.parameters())), 'lr': args.lr}]
# torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
params = list(filter(lambda p: p.requires_grad, model.parameters()))
optimizer = torch.optim.Adam(params, lr=args.lr)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.6, verbose=True)

# def train(model, optimizer, loader, epoch, device, args, iters_to_accumulate=10):
#     model.train()
#     tic = time.time()
    
#     total_loss = AverageMeter()
#     cur_loss = AverageMeter()

#     for it in range(iters_to_accumulate//len(loader)):
#         for idx, sample in enumerate(loader):
#             img_clips = sample[0]
#             gt_sal = sample[1]
#             img_clips = img_clips.to(device)
#             img_clips = img_clips.permute((0,2,1,3,4))
#             gt_sal = gt_sal.to(device)
    
#             # optimizer.zero_grad()
#             pred_sal = model(img_clips)
            
#             assert pred_sal.size() == gt_sal.size()
    
#             # print(torch.max(pred_sal), torch.min(pred_sal), torch.max(gt_sal), torch.min(gt_sal))
#             loss = loss_func(pred_sal, gt_sal, args)
#             loss = loss / iters_to_accumulate
#             loss.backward()
    

#     # if (it*idx + 1) % iters_to_accumulate == 0:
#     optimizer.step()
#     optimizer.zero_grad()
#     cur_loss.update(loss.item(), n=len(loader))
#     total_loss.update(loss.item(), n=len(loader))
        
        

#     print('[{:2d}, {:5d}] avg_loss : {:.5f}, time:{:3f} minutes'.format(epoch, idx, cur_loss.avg, (time.time()-tic)/60))
#     cur_loss.reset()
#     sys.stdout.flush()

#     return total_loss.avg

def train(model, optimizer, loader, epoch, device, args, iters_to_accumulate=10):
    model.train()
    tic = time.time()
    
    total_loss = AverageMeter()
    cc_loss = AverageMeter()
    
    optimizer.zero_grad()

    for idx, sample in enumerate(loader):
        img_clips = sample[0].to(device)
        gt_sal = sample[1].to(device)
        img_clips = img_clips.permute((0, 2, 1, 3, 4))

        pred_sal = model(img_clips)
        assert pred_sal.size() == gt_sal.size()

        loss = loss_func(pred_sal, gt_sal, args)
        loss = loss / iters_to_accumulate
        loss.backward()

        # Perform optimization step after accumulating gradients
        if (idx + 1) % iters_to_accumulate == 0 or (idx + 1) == len(loader):
            optimizer.step()
            optimizer.zero_grad()

        total_loss.update(loss.item() * iters_to_accumulate, n=1)
        cc_l = cc(pred_sal, gt_sal)
        cc_loss.update(cc_l.item(), n=1)

    print('[{:2d}, {:5d}] avg_loss : {:.5f}, time:{:3f} minutes'.format(epoch, idx, total_loss.avg, (time.time()-tic)/60))
    
    sys.stdout.flush()

    return total_loss.avg

def validate(model, loader, epoch, device, args):
    model.eval()
    tic = time.time()
    total_loss = AverageMeter()
    total_cc_loss = AverageMeter()
    total_sim_loss = AverageMeter()
    tic = time.time()
    for idx, sample in enumerate(loader):
        img_clips = sample[0]
        gt_sal = sample[1]
        img_clips = img_clips.to(device)
        img_clips = img_clips.permute((0,2,1,3,4))
        
        pred_sal = model(img_clips)
        
        gt_sal = gt_sal.squeeze(0).numpy()

        pred_sal = pred_sal.cpu().squeeze(0).numpy()
        pred_sal = cv2.resize(pred_sal, (gt_sal.shape[1], gt_sal.shape[0]))
        pred_sal = blur(pred_sal).unsqueeze(0).cuda()

        gt_sal = torch.FloatTensor(gt_sal).unsqueeze(0).cuda()

        assert pred_sal.size() == gt_sal.size()

        loss = loss_func(pred_sal, gt_sal, args)
        cc_loss = cc(pred_sal, gt_sal)
        sim_loss = similarity(pred_sal, gt_sal)

        total_loss.update(loss.item())
        total_cc_loss.update(cc_loss.item())
        total_sim_loss.update(sim_loss.item())

    print('[{:2d}, val] avg_loss : {:.5f} cc_loss : {:.5f} sim_loss : {:.5f}, time : {:3f}'.format(epoch, total_loss.avg, total_cc_loss.avg, total_sim_loss.avg, (time.time()-tic)/60))
    sys.stdout.flush()

    return total_loss.avg

# torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
best_model = None

for epoch in range(0, args.no_epochs):
    # with torch.autograd.detect_anomaly():
    loss = train(model, optimizer, train_loader, epoch, device, args)

    # for name, param in model.named_parameters():
    #     if torch.isnan(param).any():
    #         print(f"NaN detected in parameter: {name}")

    with torch.no_grad():
        val_loss = validate(model, val_loader, epoch, device, args)
        if epoch == 0 :
            val_loss = np.inf
            best_loss = val_loss
        if val_loss < best_loss:
            best_loss = val_loss
            best_model = model
            print('[{:2d},  save, {}]'.format(epoch, args.model_val_path))
            if torch.cuda.device_count() > 1:    
                torch.save(model.module.state_dict(), args.model_val_path)
            else:
                torch.save(model.state_dict(), args.model_val_path)
    print()

    if args.lr_sched:
        scheduler.step(val_loss)
