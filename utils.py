import time
from collections import OrderedDict
import os
import yaml
from os import path as osp
def scandir(dir_path,suffix=None,recursive=False,full_path = False):
    """Scan a directory to find the interested files. 扫描目录，查找指定后缀的文件

        Args:
            dir_path (str): Path of the directory.
            suffix (str | tuple(str), optional): File suffix that we are
                interested in. Default: None.  后缀
            recursive (bool, optional): If set to True, recursively scan the
                directory. Default: False. 递归扫描子目录
            full_path (bool, optional): If set to True, include the dir_path.
                Default: False.

        Returns:
            A generator for all the interested files with relative paths. 生成器，逐个返回符合条件的文件路径
    """
    if (suffix is not None) and not isinstance(suffix,(str,tuple)):
        raise TypeError('"suffix" must be a string or tuple of strings')
    root = dir_path
    def _scandir(dir_path, suffix, recursive):
        for entry in os.scandir(dir_path):
            if not entry.name.startswith('.') and entry.is_file():    #忽略.开头的隐藏文件且只关注文件
                if full_path:
                    return_path = entry.path
                else:
                    return_path = osp.relpath(entry.path, root)   #返回相对路径

                if suffix is None:  #如果不要后缀
                    yield return_path
                elif return_path.endswith(suffix):
                    yield return_path
            else:
                if recursive:
                    yield from _scandir(entry.path, suffix = suffix, recursive = recursive)
                else:
                    continue
    return _scandir(dir_path, suffix = suffix, recursive = recursive)
def ordered_yaml():
    """Support OrderedDict for yaml.

    Returns:
        yaml Loader and Dumper.
    """
    try:
        from yaml import CDumper as Dumper
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Dumper, Loader

    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

    def dict_representer(dumper, data):
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper
def get_opt(opt_path):
    with open(opt_path, mode='r',encoding='utf-8') as f:
        opt = yaml.load(f, Loader=ordered_yaml()[0])
        return opt
def copy_opt_file(opt_file, experiments_root):
    # copy the yml file to the experiment root
    import sys
    import time
    from shutil import copyfile
    cmd = ' '.join(sys.argv)
    filename = osp.join(experiments_root, osp.basename(opt_file))
    copyfile(opt_file, filename)

    with open(filename, 'r+',encoding='utf-8') as f:
        lines = f.readlines()
        lines.insert(0, f'# GENERATE TIME: {time.asctime()}\n# CMD:\n# {cmd}\n\n')
        f.seek(0)
        f.writelines(lines)
def get_time_str():  #获取当前时间
    return time.strftime("%y%m%d-%H%M%S")

def mkdir_and_rename(path):
    """mkdirs. If path exists, rename it with timestamp and create a new one.

    Args:
        path (str): Folder path.
    """
    if osp.exists(path):
        new_name = path + '_archived_' + get_time_str()
        print(f'Path already exists. Rename it to {new_name}', flush=True)
        os.rename(path, new_name)
    os.makedirs(path, exist_ok=True)

def make_exp_dirs(opt):
    """Make dirs for experiments."""
    path_opt = opt['pth_path'].copy()
    # if opt['is_train']:
    #     mkdir_and_rename(path_opt.pop('experiments_root'))
    # else:
    #     mkdir_and_rename(path_opt.pop('results_root'))
    for key, path in path_opt.items():
        if ('strict_load' in key) or ('pretrain_network' in key) or ('log' in key) or  ('models' in key) or ('training_states' in key) or ('resume_state' in key):
            continue
        else:
            os.makedirs(path, exist_ok=True)
def dict2str(opt, indent_level=1):
    """dict to string for printing options.

    Args:
        opt (dict): Option dict.
        indent_level (int): Indent level. Default: 1.

    Return:
        (str): Option string for printing.
    """
    msg = '\n'
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += ' ' * (indent_level * 2) + k + ':['
            msg += dict2str(v, indent_level + 1)
            msg += ' ' * (indent_level * 2) + ']\n'
        else:
            msg += ' ' * (indent_level * 2) + k + ': ' + str(v) + '\n'
    return msg
def check_resume(opt, resume_iter):
    """Check resume states and pretrain_network paths.

    Args:
        opt (dict): Options.
        resume_iter (int): Resume iteration.
    """
    if opt['resume']['resume_training']:
        # get all the networks
        networks = [key for key in opt.keys() if key.startswith('network_')]
        flag_pretrain = False
        for network in networks:
            if opt['resume'].get('pretrain_network') is not None:
                flag_pretrain = True
        if flag_pretrain:
            print('pretrain_network path will be ignored during resuming.')
        # set pretrained model paths
        for network in networks:
            name = f'pretrain_{network}'
            basename = network.replace('network_', '')
            if opt['resume'].get('ignore_resume_networks') is None or (network
                                                                     not in opt['resum']['ignore_resume_networks']):
                opt['pth_path'][name] = osp.join(opt['name'], f'net_{basename}_{resume_iter}.pth')
                print(f"Set {name} to {opt['pth_path'][name]}")

        # change param_key to params in resume
        param_keys = [key for key in opt['pth_path'].keys() if key.startswith('param_key')]
        for param_key in param_keys:
            if opt['pth_path'][param_key] == 'params_ema':
                opt['pth_path'][param_key] = 'params'
                print(f'Set {param_key} to params')