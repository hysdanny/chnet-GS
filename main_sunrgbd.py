import argparse
import os

import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import time
import csv
from dataloaders.nyu_chnet import input_options,NYU
from metrics_indoor import AverageMeter, Result
import criteria
import helper
import vis_utils

import matplotlib.pyplot as plt

from model_2d import CHNet

import matplotlib
import logging
from datetime import datetime

matplotlib.use('AGG')


parser = argparse.ArgumentParser(description='CHNet')
parser.add_argument('--workers',
                    default=4,
                    type=int,
                    metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--epochs',
                    default=100,
                    type=int,
                    metavar='N',
                    help='number of total epochs to run (default: 100)')
parser.add_argument('--start-epoch',
                    default=0,
                    type=int,
                    metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--start-epoch-bias',
                    default=0,
                    type=int,
                    metavar='N',
                    help='manual epoch number bias(useful on restarts)')
parser.add_argument('-c',
                    '--criterion',
                    metavar='LOSS',
                    default='l2',
                    choices=criteria.loss_names,
                    help='loss function: | '.join(criteria.loss_names) +
                    ' (default: l2)')
parser.add_argument('-b',
                    '--batch-size',
                    default=1,
                    type=int,
                    help='mini-batch size (default: 1)')
parser.add_argument('--lr',
                    '--learning-rate',
                    default=1e-3,
                    type=float,
                    metavar='LR',
                    help='initial learning rate (default 1e-5)')
parser.add_argument('--weight-decay',
                    '--wd',
                    default=1e-6,
                    type=float,
                    metavar='W',
                    help='weight decay (default: 0)')
parser.add_argument('--print-freq',
                    '-p',
                    default=10,
                    type=int,
                    metavar='N',
                    help='print frequency (default: 10)')
parser.add_argument('--resume',
                    default='',
                    type=str,
                    metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--data-folder',
                    default='/mnt/nvme2/share',
                    type=str,
                    metavar='PATH',
                    help='data folder (default: none)')
parser.add_argument('--data-folder-train-txt',
                    default='/home/ray/3DGS/code_backup/dataloaders/sunrgbd_training_images.txt',
                    type=str,
                    metavar='PATH',
                    help='data folder (default: none)')
parser.add_argument('--data-folder-test-txt',
                    default='/home/ray/3DGS/code_backup/dataloaders/sunrgbd_testing_images.txt',
                    type=str,
                    metavar='PATH',
                    help='data folder (default: none)')
parser.add_argument('--data-folder-save',
                    default='submit_test/',
                    type=str,
                    metavar='PATH',
                    help='data folder test results(default: none)')
parser.add_argument('-i',
                    '--input',
                    type=str,
                    default='rgbd',
                    choices=input_options,
                    help='input: | '.join(input_options))
parser.add_argument('--jitter',
                    type=float,
                    default=0.1,
                    help='color jitter for images')
parser.add_argument('--rank-metric',
                    type=str,
                    default='rmse',
                    choices=[m for m in dir(Result()) if not m.startswith('_')],
                    help='metrics for which best result is saved')

parser.add_argument('-e', '--evaluate', default='', type=str, metavar='PATH')
parser.add_argument('--test', action="store_true", default=False,
                    help='save result kitti test dataset for submission')
parser.add_argument('--cpu', action="store_true", default=False, help='run on cpu')

#random cropping
parser.add_argument('--not-random-crop', action="store_true", default=False,
                    help='prohibit random cropping')
parser.add_argument('-he', '--random-crop-height', default=320, type=int, metavar='N',
                    help='random crop height')
parser.add_argument('-w', '--random-crop-width', default=1216, type=int, metavar='N',
                    help='random crop height')
parser.add_argument('--num_sample',
                    type=int,
                    default=500,
                    help='number of sparse samples')



args = parser.parse_args()
args.result = os.path.join('', 'results')
args.use_rgb = ('rgb' in args.input)
args.use_d = 'd' in args.input
args.use_g = 'g' in args.input
args.val_h = 352
args.val_w = 1216
print(args)

cuda = torch.cuda.is_available() and not args.cpu
if cuda:
    import torch.backends.cudnn as cudnn
    cudnn.benchmark = True
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print("=> using '{}' for computation.".format(device))

# define loss functions
"""depth_criterion = criteria.MultiMaskedMSELoss((1.,100.,1.),0.1) if (
    args.criterion == 'l2') else criteria.MaskedL1Loss()"""
"""depth_criterion = criteria.multi_MaskedMSELoss() if (
    args.criterion == 'l2') else criteria.MaskedL1Loss()"""    
depth_criterion = criteria.AuxCDMSE_MainMSE_Loss(weights=(0,10, 10, 1.)) if (
    args.criterion == 'l2') else criteria.MaskedL1Loss()
#multi batch
multi_batch_size = 1

def iterate(mode, args, loader, model, optimizer, logger, epoch):
    # actual_epoch = epoch - args.start_epoch + args.start_epoch_bias
    
    block_average_meter = AverageMeter()
    block_average_meter.reset(False)
    average_meter = AverageMeter()
    meters = [block_average_meter, average_meter]

    # switch to appropriate mode
    assert mode in ["train", "val", "eval", "test_prediction", "test_completion"], \
        "unsupported mode: {}".format(mode)
    if mode == 'train':
        model.train()
        lr = helper.adjust_learning_rate(args.lr, optimizer, epoch, args)
    else:
        model.eval()
        lr = 0

    torch.cuda.empty_cache()

 
    for i, batch_data in enumerate(loader):
        dstart = time.time()
        batch_data = {
            key: val.to(device)
            for key, val in batch_data.items() if val is not None
        }

        gt = batch_data[
            'depth'] if mode != 'test_prediction' and mode != 'test_completion' else None
        data_time = time.time() - dstart

        pred = None
        start = None
        gpu_time = 0

        torch.cuda.synchronize()
        start = time.time()
        # 高斯模型
        if i == 0:
            preds = model(batch_data,save_img = True,epoch=epoch)
        else:
            preds = model(batch_data)

        if(args.evaluate):
            torch.cuda.synchronize()
            gpu_time = time.time() - start
        # chnet模型


        if mode == 'train':
            # loss = depth_criterion(preds, gt,batch_data['depth_sp'])
            loss = depth_criterion(preds, gt,batch_data)

            # 确保 stage_losses 是列表，并且非空
            assert isinstance(loss, list) and len(loss) > 0, "stage_losses 应该是一个非空列表"

            if i % multi_batch_size == 0:
                optimizer.zero_grad()
            sum(loss).backward()

            if i % multi_batch_size == (multi_batch_size - 1) or i == (len(loader) - 1):
                optimizer.step()

            # 动态生成 log 信息
            loss_log = " | ".join([f"stage_{idx+1}: {loss:.4f}" for idx, loss in enumerate(loss)])
            
            log_msg = (
                f"[Epoch {epoch}][Iter {i}/{len(loader)}] "
                f"Total: {sum(loss).item():.4f} | {loss_log}"
            )
            print(log_msg)
            logging.info(log_msg)
        # print(mode)
        pred = preds[-1]
        if mode == "test_completion":
            str_i = str(i)
            path_i = str_i.zfill(10) + '.png'
            path = os.path.join(args.data_folder_save, path_i)
            vis_utils.save_depth_as_uint16png_upload(pred, path)

        if(not args.evaluate):
            gpu_time = time.time() - start
        # measure accuracy and record loss
        with torch.no_grad():
            mini_batch_size = next(iter(batch_data.values())).size(0)
            result = Result()
            if mode != 'test_prediction' and mode != 'test_completion':
                result.evaluate(preds[-1].data, gt.data)
                [
                    m.update(result, gpu_time, data_time, mini_batch_size)
                    for m in meters
                ]

                if mode != 'train':
                    logger.conditional_print(mode, i, epoch, lr, len(loader),
                                     block_average_meter, average_meter)
                logger.conditional_save_img_comparison(mode, i, batch_data, pred,
                                                   epoch)
                logger.conditional_save_pred(mode, i, pred, epoch)

    avg = logger.conditional_save_info(mode, average_meter, epoch)
    is_best = logger.rank_conditional_save_best(mode, avg, epoch)
    if is_best and not (mode == "train"):
        logger.save_img_comparison_as_best(mode, epoch)
    logger.conditional_summarize(mode, avg, is_best)

  
    return avg, is_best

def main():
    global args
    checkpoint = None
    is_eval = False
    if args.evaluate:
        args_new = args
        if os.path.isfile(args.evaluate):
            print("=> loading checkpoint '{}' ... ".format(args.evaluate),
                  end='')
            checkpoint = torch.load(args.evaluate, map_location=device)
            #args = checkpoint['args']
            args.start_epoch = checkpoint['epoch'] + 1
            args.data_folder = args_new.data_folder
            args.val = args_new.val
            is_eval = True

            print("Completed.")
        else:
            is_eval = True
            print("No model found at '{}'".format(args.evaluate))
            #return

    elif args.resume:  # optionally resume from a checkpoint
        args_new = args
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}' ... ".format(args.resume),
                  end='')
            checkpoint = torch.load(args.resume, map_location=device)

            args.start_epoch = checkpoint['epoch'] + 1
            args.data_folder = args_new.data_folder
            args.val = args_new.val
            print("Completed. Resuming from epoch {}.".format(
                checkpoint['epoch']))
        else:
            print("No checkpoint found at '{}'".format(args.resume))
            return

    print("=> creating model and optimizer ... ", end='')

    model = CHNet().to(device)

    model_named_params = None
    optimizer = None

    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'], strict=True)
        print("=> checkpoint state loaded.")

    logger = helper.logger(args)
    if checkpoint is not None:
        logger.best_result = checkpoint['best_result']
        
    print("=> logger created.")

    log_filename = os.path.join(helper.get_folder_name(args), f"training_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
    logging.basicConfig(
        filename=log_filename,
        filemode="a",  # 追加模式
        format="%(asctime)s - %(message)s",
        level=logging.INFO
    )

    test_dataset = None
    test_loader = None
    """if (args.test):
        test_dataset = NYU('test_completion', args)
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=True)
        iterate("test_completion", args, test_loader, model, None, logger, 0)
        return"""

    val_dataset = NYU('val', '/mnt/nvme2/share/nyudepthv2',num_sample=args.num_sample, rand_scale=False, scale_kcam=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size= 2,
        shuffle=False,
        num_workers=2,
        pin_memory=True)  # set batch size to be 1 for validation
    print("\t==> val_loader size:{}".format(len(val_loader)))

    if is_eval == True:
        for p in model.parameters():
            p.requires_grad = False

        result, is_best = iterate("val", args, val_loader, model, None, logger,
                              args.start_epoch - 1)
        return

    else:
        model_named_params = [
            p for _, p in model.named_parameters() if p.requires_grad
        ]
        optimizer = torch.optim.Adam(model_named_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99))
    print("completed.")

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
        del checkpoint
        
    model = torch.nn.DataParallel(model)

    # Data loading code
    print("=> creating data loaders ... ")
    if not is_eval:
        train_dataset = NYU('train', '/mnt/nvme2/share/nyudepthv2', num_sample=args.num_sample, rand_scale=False, scale_kcam=True)
        train_loader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=args.batch_size,
                                                   shuffle=True,
                                                   num_workers=args.workers,
                                                   pin_memory=True,
                                                   sampler=None)
        print("\t==> train_loader size:{}".format(len(train_loader)))

    print("=> starting main loop ...")
    for epoch in range(args.start_epoch, args.epochs):
        print("=> starting training epoch {} ..".format(epoch))
        iterate("train", args, train_loader, model, optimizer, logger, epoch)  # train for one epochstate

        # validation memory reset
        for p in model.parameters():
            p.requires_grad = False
        result, is_best = iterate("val", args, val_loader, model, None, logger, epoch)  # evaluate on validation set

        for p in model.parameters():
            p.requires_grad = True

        helper.save_checkpoint({ # save checkpoint
            'epoch': epoch,
            'model': model.module.state_dict(),
            'best_result': logger.best_result,
            'optimizer' : optimizer.state_dict(),
            'args' : args,
        }, is_best, epoch, logger.output_directory)

    # --------------------锁定内存和计算率------------------------- # 
    with torch.no_grad():
        busy_a = torch.randn(4096, 4096, device="cuda")   # 约占 128 MB
        busy_b = torch.randn(4096, 4096, device="cuda")

    try:
        while True:
        # 2. 做一次矩阵乘法（cublas/GPU核心会满负荷）
            _ = busy_a @ busy_b

        # 3. 同步，确保真正执行而不是异步排队
            torch.cuda.synchronize()

        # 4. 可选：控制“忙”与“闲”的占比，避免 100 % 占卡
            time.sleep(0.05)  # 每 50 ms 休 50 ms，大约 50% 利用率
    except KeyboardInterrupt:
        print("检测到 Ctrl+C，程序即将退出并释放显存。")

if __name__ == '__main__':
    main()