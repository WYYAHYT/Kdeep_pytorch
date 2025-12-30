import argparse
import os
import random
import shutil
import time
import warnings
from datetime import datetime
try:
    import h5py  # type: ignore
except ImportError:
    h5py = None
try:
    import wandb  # type: ignore
except ImportError:
    wandb = None
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
#from torch.utils.tensorboard import SummaryWriter
from model import cnnscore, vggnet
from dataset import CustomDataset, H5Dataset, AugmentedH5Dataset, RandomAugmentedH5Dataset

parser = argparse.ArgumentParser(description='PyTorch DLSCORE-CNN Training')
parser.add_argument('data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('--augmented', action='store_true',
                    help='use 24-rotation data augmentation (recommended for paper accuracy)')
parser.add_argument('--random-augment', action='store_true',
                    help='use random rotation augmentation (more memory efficient)')
parser.add_argument('--model', type=str, default='cnnscore', choices=['cnnscore', 'vggnet'],
                    help='model architecture: cnnscore (SqueezeNet, recommended) or vggnet')
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 8)')
parser.add_argument('--epochs', default=100, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=32, type=int,
                    metavar='N',
                    help='mini-batch size (default: 32), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--lr', '--learning-rate', default=1e-4, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                    help='evaluate model on validation set')
parser.add_argument('--world-size', default=1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=0, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://127.0.0.1:23456', type=str,
                    help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
                    help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
parser.add_argument('--multiprocessing-distributed', action='store_true',
                    help='Use multi-processing distributed training to launch '
                         'N processes per node, which has N GPUs. This is the '
                         'fastest way to use PyTorch for either single node or '
                         'multi node data parallel training')
# Logging and experiment tracking
parser.add_argument('--run-name', default='', type=str,
                    help='custom run name (default: auto-generated with timestamp)')
parser.add_argument('--save-dir', default='runs', type=str,
                    help='directory to save checkpoints and logs (default: runs/)')
parser.add_argument('--wandb', action='store_true',
                    help='use Weights & Biases for logging')
parser.add_argument('--wandb-project', default='kdeep-training', type=str,
                    help='W&B project name (default: kdeep-training)')
parser.add_argument('--wandb-entity', default='', type=str,
                    help='W&B entity/team name (optional)')

best_loss = np.inf
#writer = SummaryWriter('runs/')

def h5_keys(path):
    """Return top-level keys of an H5 file; empty list if unavailable."""
    if h5py is None:
        raise ImportError("h5py is required to read H5 datasets. Install via `pip install h5py`.")
    try:
        with h5py.File(path, 'r') as f:
            return list(f.keys())
    except OSError:
        return []

def main():
    args = parser.parse_args()

    # 创建运行目录（基于时间戳）
    if not args.run_name:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        augment_suffix = '_aug24' if args.augmented else ('_randaug' if args.random_augment else '')
        args.run_name = f"{args.model}_{timestamp}{augment_suffix}"
    
    args.run_dir = os.path.join(args.save_dir, args.run_name)
    os.makedirs(args.run_dir, exist_ok=True)
    
    # 打印训练配置
    print("="*80)
    print("KDEEP PyTorch 训练配置")
    print("="*80)
    print(f"运行名称: {args.run_name}")
    print(f"保存目录: {args.run_dir}")
    print(f"模型: {args.model}")
    print(f"数据增强: {'完整24旋转' if args.augmented else ('随机旋转' if args.random_augment else '无')}")
    print(f"训练轮数: {args.epochs}")
    print(f"批次大小: {args.batch_size}")
    print(f"学习率: {args.lr}")
    print(f"GPU: {args.gpu if args.gpu is not None else 'auto'}")
    if args.wandb:
        print(f"W&B日志: 启用 (项目: {args.wandb_project})")
    print("="*80)
    
    # 初始化 Weights & Biases
    if args.wandb:
        if wandb is None:
            print("警告: wandb未安装，跳过W&B日志记录。请运行: pip install wandb")
            args.wandb = False
        else:
            wandb_kwargs = {
                'project': args.wandb_project,
                'name': args.run_name,
                'config': vars(args),
                'dir': args.run_dir,
            }
            if args.wandb_entity:
                wandb_kwargs['entity'] = args.wandb_entity
            
            wandb.init(**wandb_kwargs)
            print(f"W&B初始化成功: {wandb.run.url}")

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        # Since we have ngpus_per_node processes per node, the total world_size
        # needs to be adjusted accordingly
        args.world_size = ngpus_per_node * args.world_size
        # Use torch.multiprocessing.spawn to launch distributed processes: the
        # main_worker process function
        mp.spawn(main_worker, nprocs=ngpus_per_node,
                 args=(ngpus_per_node, args))
    else:
        # Simply call main_worker function
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    global best_loss
    args.gpu = gpu

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            # For multiprocessing distributed training, rank needs to be the
            # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)
    # create model
    print("=> creating model '{}'".format(args.model))
    if args.model == 'cnnscore':
        model = cnnscore()
        print("使用 CNNScore (SqueezeNet) 模型 - 论文推荐架构")
    else:
        model = vggnet()
        print("使用 VGGNet 模型")
    print(model)


    if args.distributed:
        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            # When using a single GPU per process and per
            # DistributedDataParallel, we need to divide the batch size
            # ourselves based on the total number of GPUs we have
            args.batch_size = int(args.batch_size / ngpus_per_node)
            args.workers = int(
                (args.workers + ngpus_per_node - 1) / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[args.gpu])
        else:
            model.cuda()
            # DistributedDataParallel will divide and allocate batch_size to all
            # available GPUs if device_ids are not set
            model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        # DataParallel will divide and allocate batch_size to all available GPUs
        model = torch.nn.DataParallel(model).cuda()

    # define loss function (criterion) and optimizer

    criterion = nn.MSELoss().cuda(args.gpu)
    # 使用论文中的优化器参数: beta_1=0.99 (原来是0.9)
    optimizer = torch.optim.Adam(
        model.parameters(), args.lr, betas=(0.99, 0.999))
    print(f"优化器: Adam (lr={args.lr}, betas=(0.99, 0.999))")

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                if args.gpu is None:
                    checkpoint = torch.load(args.resume, weights_only=False)
                else:
                    loc = 'cuda:{}'.format(args.gpu)
                    checkpoint = torch.load(args.resume, map_location=loc, weights_only=False)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            best_loss = checkpoint['best_loss']
            if args.gpu is not None:
                print(args.gpu)
                # best_loss1 may be from a checkpoint from a different GPU
                best_loss = best_loss.to(args.gpu)

            # 处理键名不匹配问题（DataParallel 与普通模型之间的转换）
            state_dict = checkpoint['state_dict']
            from collections import OrderedDict
            new_state_dict = OrderedDict()

            # 检查当前模型和checkpoint的键名格式是否匹配
            model_keys = list(model.state_dict().keys())
            checkpoint_keys = list(state_dict.keys())
            model_has_module = model_keys[0].startswith('module.') if model_keys else False
            checkpoint_has_module = checkpoint_keys[0].startswith('module.') if checkpoint_keys else False

            # 根据需要添加或移除 'module.' 前缀
            if model_has_module and not checkpoint_has_module:
                # 当前模型有DataParallel包装，但checkpoint没有 -> 添加前缀
                for k, v in state_dict.items():
                    new_state_dict['module.' + k] = v
            elif not model_has_module and checkpoint_has_module:
                # 当前模型没有DataParallel包装，但checkpoint有 -> 移除前缀
                for k, v in state_dict.items():
                    new_state_dict[k[7:]] = v
            else:
                # 格式匹配，直接使用
                new_state_dict = state_dict

            model.load_state_dict(new_state_dict)
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    cudnn.benchmark = True

    # Data loading code: prefer H5Dataset when a .h5 file is provided
    if os.path.isfile(args.data) and args.data.endswith('.h5'):
        print("\n数据加载配置:")
        print(f"  数据文件: {args.data}")

        # 选择数据增强策略
        if args.augmented and args.random_augment:
            print("  警告: --augmented 和 --random-augment 同时指定，将使用 --augmented (完整24旋转)")
            args.random_augment = False

        if args.augmented:
            print("  数据增强: 完整24种旋转 (数据集扩大24倍)")
            print("  注意: 这将增加训练时间，但能显著提升精度到0.8+")
            train_dataset = AugmentedH5Dataset(args.data, split='train', augment=True)
            # 验证集也使用增强 - 用于测试时平均 (Test-Time Augmentation)
            print("  测试集增强: 启用 (预测时对24种旋转取平均以减少方差)")
            test_dataset = AugmentedH5Dataset(args.data, split='test', augment=True)
        elif args.random_augment:
            print("  数据增强: 随机旋转 (每个样本随机选择24种旋转之一)")
            print("  优点: 内存友好，仍能提升精度")
            train_dataset = RandomAugmentedH5Dataset(args.data, split='train', augment=True)
            # 测试时使用完整增强并平均
            print("  测试集增强: 启用 (预测时对24种旋转取平均以减少方差)")
            test_dataset = AugmentedH5Dataset(args.data, split='test', augment=True)
        else:
            print("  数据增强: 未启用")
            print("  提示: 使用 --augmented 或 --random-augment 可提升精度到论文水平")
            train_dataset = H5Dataset(args.data, split='train')
            test_dataset = H5Dataset(args.data, split='test')

        # 检查可用的数据集
        available = set(h5_keys(args.data))
        print(f"  可用数据集: {available}")

    else:
        print(f"\n从目录加载数据: {args.data}")
        train_dir = os.path.join(args.data, 'train')
        val_dir = os.path.join(args.data, 'test')
        train_dataset = CustomDataset(train_dir)
        test_dataset = CustomDataset(val_dir)

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset)
    else:
        train_sampler = None

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(
            train_sampler is None),
        num_workers=args.workers, pin_memory=True, sampler=train_sampler)

    val_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=24, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # 标记是否使用测试时增强
    args.test_time_augment = (args.augmented or args.random_augment)

    if args.evaluate:
        validate(val_loader, model, criterion, args)
        return

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        #adjust_learning_rate(optimizer, epoch, args)

        # train for one epoch
        train(train_loader, model, criterion, optimizer, epoch, args)

        # evaluate on validation set
        loss = validate(val_loader, model, criterion, args)

        # remember best loss and save checkpoint
        is_best = loss < best_loss
        best_loss = min(loss, best_loss)

        if not args.multiprocessing_distributed or (args.multiprocessing_distributed
                                                    and args.rank % ngpus_per_node == 0):
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'best_loss': best_loss,
                'optimizer': optimizer.state_dict(),
            }, is_best, args)
            
            # 每个epoch结束时记录到wandb
            if args.wandb and wandb is not None:
                wandb.log({
                    'epoch': epoch + 1,
                    'best_loss': best_loss,
                })
    
    # 训练完成，关闭wandb
    if args.wandb and wandb is not None:
        wandb.finish()
        print("W&B日志记录已完成")


def train(train_loader, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':6.3f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses],
        prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    end = time.time()
    for i, (input, target) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)

        # compute output
        output, _ = model(input)
        loss = criterion(output, target)

        # measure and record loss
        losses.update(loss.item(), input.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)
            
            # 记录到wandb
            if args.wandb and wandb is not None:
                wandb.log({
                    'train/loss': losses.val,
                    'train/loss_avg': losses.avg,
                    'train/batch_time': batch_time.val,
                    'train/data_time': data_time.val,
                    'epoch': epoch,
                    'step': epoch * len(train_loader) + i,
                })


def pearsonr(x, y):
    """
    Mimics `scipy.stats.pearsonr`

    Arguments
    ---------
    x : 1D torch.Tensor
    y : 1D torch.Tensor

    Returns
    -------
    r_val : float
        pearsonr correlation coefficient between x and y
    """
    mean_x = torch.mean(x)
    mean_y = torch.mean(y)
    xm = x.sub(mean_x)
    ym = y.sub(mean_y)
    r_num = xm.dot(ym)
    r_den = torch.norm(xm, 2) * torch.norm(ym, 2)
    r_val = r_num / r_den
    return r_val


def validate(val_loader, model, criterion, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':6.3f')
    all_targets = []
    all_predictions = []
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses],
        prefix='Test: ')

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        end = time.time()
        for i, (input, target) in enumerate(val_loader):
            if args.gpu is not None:
                input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)

            # compute output
            output, last_layer_features = model(input)
            loss = criterion(output, target)

            # collect all predictions and targets
            all_targets.append(target.cpu().view(-1))
            all_predictions.append(output.cpu().view(-1))

            losses.update(loss.item(), input.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                progress.display(i)

        # Concatenate all batches
        actual_values = torch.cat(all_targets)
        predicted_values = torch.cat(all_predictions)

        # 如果使用测试时增强，对24个旋转的预测结果取平均
        if hasattr(args, 'test_time_augment') and args.test_time_augment:
            print("\n应用测试时增强平均 (TTA)...")
            # 每24个样本属于同一个原始样本的不同旋转
            num_original_samples = len(predicted_values) // 24
            
            # 重塑为 (num_samples, 24) 并取平均
            predicted_values_reshaped = predicted_values[:num_original_samples * 24].view(num_original_samples, 24)
            actual_values_reshaped = actual_values[:num_original_samples * 24].view(num_original_samples, 24)
            
            # 对24个旋转取平均
            predicted_values_avg = predicted_values_reshaped.mean(dim=1)
            # 标签应该都相同，取第一个
            actual_values_avg = actual_values_reshaped[:, 0]
            
            # 使用平均后的值计算指标
            pr = pearsonr(actual_values_avg, predicted_values_avg).item()
            mseloss = criterion(predicted_values_avg, actual_values_avg).item()
            print('Test (TTA平均后): [{0}/{0}]\t Pearson R: {1:.4f}\t MSE loss: {2:.4f}'.format(
                len(val_loader), pr, mseloss))
            print(f'原始样本数: {num_original_samples}, 增强样本数: {len(predicted_values)}')
        else:
            pr = pearsonr(actual_values, predicted_values).item()
            mseloss = criterion(predicted_values, actual_values).item()
            print('Test: [{0}/{0}]\t Pearson R: {1:.4f}\t MSE loss: {2:.4f}'.format(
                len(val_loader), pr, mseloss))
        
        # 记录到wandb
        if args.wandb and wandb is not None:
            wandb.log({
                'val/mse_loss': mseloss,
                'val/pearson_r': pr,
                'val/batch_time': batch_time.avg,
            })

    return mseloss


def save_checkpoint(state, is_best, args, filename='checkpoint.pth.tar'):
    """保存checkpoint到运行目录"""
    # 保存到运行目录
    save_path = os.path.join(args.run_dir, filename)
    torch.save(state, save_path)
    
    if is_best:
        best_path = os.path.join(args.run_dir, 'model_best.pth.tar')
        shutil.copyfile(save_path, best_path)
        print(f"保存最佳模型到: {best_path}")
        
        # 记录到wandb
        if args.wandb and wandb is not None:
            wandb.run.summary['best_loss'] = state['best_loss']
            wandb.run.summary['best_epoch'] = state['epoch']


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    lr = args.lr * (0.1 ** (epoch // 30))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()
