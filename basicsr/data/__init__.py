import numpy as np
import random
import torch
import torch.utils.data
from copy import deepcopy
from functools import partial
from basicsr. data. paired_image_dataset import PairedImageDataset
from basicsr. data.sampler import EnlargedSampler,CPUPrefetcher
from logger import get_root_logger
from basicsr. data. data_utils import *
__all__ = ['build_dataset', 'build_dataloader','EnlargedSampler','CPUPrefetcher']
# scan all the files under the data folder with '_dataset' in file names
def build_dataset(dataset_opt):
    """Build dataset from options.

    Args:
        dataset_opt (dict): Configuration for dataset. It must contain:
            name (str): Dataset name.
            type (str): Dataset type.
    """
    dataset_opt = deepcopy(dataset_opt)
    dataset = PairedImageDataset(dataset_opt)
    logger = get_root_logger()
    logger.info(f'Dataset [{dataset.__class__.__name__}] - {dataset_opt["name"]} is built.')
    return dataset
def build_dataloader(dataset, dataset_opt, num_gpu=1, dist=False, sampler=None, seed=None):
    """Build dataloader.

    Args:
        dataset (torch.utils.data.Dataset): Dataset.
        dataset_opt (dict): Dataset options. It contains the following keys:
            phase (str): 'train' or 'val'.
            num_worker_per_gpu (int): Number of workers for each GPU.
            batch_size_per_gpu (int): Training batch size for each GPU.
        num_gpu (int): Number of GPUs. Used only in the train phase.
            Default: 1.
        dist (bool): Whether in distributed training. Used only in the train
            phase. Default: False.
        sampler (torch.utils.data.sampler): Data sampler. Default: None.
        seed (int | None): Seed. Default: None
    """
    phase = dataset_opt.get('phase','val')  #没定义phase就是val阶段
    if phase == 'train':
        if dist:  # distributed training
            batch_size = dataset_opt['batch_size_per_gpu']
            num_workers = dataset_opt['num_worker_per_gpu']
        else:  # non-distributed training
            multiplier = 1 if num_gpu == 0 else num_gpu
            batch_size = dataset_opt['batch_size_per_gpu'] * multiplier
            num_workers = dataset_opt['num_worker_per_gpu'] * multiplier
        dataloader_args = dict(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            sampler=sampler,
            drop_last=True)
        if sampler is None:
            dataloader_args['shuffle'] = True
        dataloader_args['worker_init_fn'] = partial(
            worker_init_fn, num_workers=num_workers, seed=seed) if seed is not None else None
    else: # validation
        dataloader_args = dict(dataset=dataset, batch_size=1, shuffle=False, num_workers=0)



    dataloader_args['pin_memory'] = dataset_opt.get('pin_memory', False)
    dataloader_args['persistent_workers'] = dataset_opt.get('persistent_workers', False)


    # prefetch_mode=None: Normal dataloader
    # prefetch_mode='cuda': dataloader for CUDAPrefetcher
    return torch.utils.data.DataLoader(**dataloader_args)
#def worker_init_fn(worker_id, num_workers, rank, seed):
def worker_init_fn(worker_id, num_workers,  seed,rank = 1):
    # Set the worker seed to num_workers * rank + worker_id + seed
    worker_seed = num_workers * rank + worker_id + seed
    np.random.seed(worker_seed)
    random.seed(worker_seed)


