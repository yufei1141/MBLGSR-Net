import importlib
from copy import deepcopy
from os import path as osp
from logger import get_root_logger
from utils import scandir
from basicsr.models.sr_base_model import SRBaseModel

def build_model(opt):
    """Build model from options.

    Args:
        opt (dict): Configuration. It must contain:
            model_type (str): Model type.
    """
    opt = deepcopy(opt)
    model = SRBaseModel(opt)
    logger = get_root_logger()
    logger.info(f'Model [{model.__class__.__name__}] is created.')
    return model