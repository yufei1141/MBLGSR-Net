import logging
import torch
from os import path as osp
import sys

from basicsr.data import build_dataloader, build_dataset
from basicsr.models import build_model
from utils import get_time_str, make_exp_dirs,dict2str,get_opt
from logger import get_root_logger
def test_pipeline(opt_path):
    opt = get_opt(opt_path)

    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    # mkdir and initialize loggers
    make_exp_dirs(opt)
    log_file = osp.join(opt['pth_path']['log'], f"test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(logger_name='basicsr', log_level=logging.INFO, log_file=log_file)
    logger.info(dict2str(opt))

    # create test dataset and dataloader
    test_loaders = []
    for _, dataset_opt in sorted(opt['datasets'].items()):
        test_set = build_dataset(dataset_opt)
        test_loader = build_dataloader(
            test_set, dataset_opt, num_gpu=opt['num_gpu'], sampler=None, seed=opt['manual_seed'])
        logger.info(f"Number of test images in {dataset_opt['name']}: {len(test_set)}")
        test_loaders.append(test_loader)

    # create model  可是model和net_work是分开构建的
    model = build_model(opt)
    for test_loader in test_loaders:
        test_set_name = test_loader.dataset.opt['name']
        logger.info(f'Testing {test_set_name}...')
        model.validation(test_loader, current_iter=opt['name'], tb_logger=None, save_img=opt['val']['save_img'])   #只用了一个函数构建测试部分


if __name__ == '__main__':
    test_pipeline('/home/user21312236/user24215442/sisr_0524/pipeline/experiment/mysr_eval_v1.yml')


