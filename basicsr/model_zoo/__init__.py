import importlib
from copy import deepcopy
from os import path as osp
from logger import get_root_logger

def build_network(opt):
    """直接从指定文件加载模型并传递 opt。

    Args:
        opt (dict): 模型配置参数。
        model_path (str): 模型文件路径。

    Returns:
        nn.Module: 构建的模型实例。
    """
    opt = deepcopy(opt)
    model_path = opt.pop('model_path')
    module_name = osp.splitext(osp.basename(model_path))[0]

    # 动态导入模型文件
    spec = importlib.util.spec_from_file_location(module_name, model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # 假设模型类名与文件名一致（可根据实际情况修改）
    model_class = getattr(module, module_name)
    print(model_class)

    # 创建模型实例，传递 opt
    net = model_class(**opt['model_settings'])

    logger = get_root_logger()
    logger.info(f'Network [{net.__class__.__name__}] is created from {model_path}.')
    return net