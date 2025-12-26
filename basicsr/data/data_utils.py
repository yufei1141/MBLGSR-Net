import cv2
import torch
import numpy as np
import random
import os
import math
from os import path as osp
from torchvision.utils import make_grid
from utils import scandir
def mod_crop(img,scale):
    """
    测试时使用，输入img为h,w,c,靠左剪裁
    Args:
        img(ndarray)
        scale(int)
    return:
    ndarray
    """
    img = img.copy()
    if img.ndim in (2, 3):
        h,w = img.shape[0],img.shape[1]
        h_remain,w_remain = h % scale,w % scale
        img = img[:h-h_remain,:w-w_remain,:]
    else:
        raise ValueError(f'Wrong img ndim: {img.ndim}.')
    return img

def paired_paths_from_folder(folders,keys,filename_tmpl):
    """
    Generate paired paths from folders.
     Args:
            folders (list[str]): A list of folder path. The order of list should
                be [input_folder, gt_folder].
            keys (list[str]): A list of keys identifying folders. The order should
                be in consistent with folders, e.g., ['lq', 'gt'].
            filename_tmpl (str): Template for each filename. Note that the
                template excludes the file extension. Usually the filename_tmpl is
                for files in the input folder.

        Returns:
            list[str]: Returned path list.
     """
    assert len(folders) == 2,(f'The len of folders should be 2 with [input_folder, gt_folder].But got {len(folders)}')
    assert len(keys) == 2,(f'The len of keys should be 2 with [input_key, gt_key]. But got {len(keys)}')

    input_folder,gt_folder = folders
    input_key,gt_key = keys
    if type(input_folder) is list:
        paths = []
        for idx in range(len(input_folder)):
            gt_paths = list(scandir(gt_folder[idx]))
            for gt_path in gt_paths:
                basename,ext = osp.splitext(osp.basename(gt_path))
                input_name = f'{filename_tmpl.format(basename)}{ext}'
                input_path = osp.join(input_folder[idx],input_name)
                gt_path = osp.join(gt_folder[idx],gt_path)
                paths.append(dict([(f'{input_key}_path',input_path),(f'{gt_key}_path',gt_path)]))
    else:
        input_paths = list(scandir(input_folder))
        gt_paths = list(scandir(gt_folder))
        assert len(input_paths) == len(gt_paths), (f'{input_key} and {gt_key} datasets have different number of images: '
                                                   f'{len(input_paths)}, {len(gt_paths)}.')
        paths = []
        for gt_path in gt_paths:
            basename, ext = osp.splitext(osp.basename(gt_path))
            input_name = f'{filename_tmpl.format(basename)}{ext}'
            input_path = osp.join(input_folder, input_name)
            assert input_name in input_paths, f'{input_name} is not in {input_key}_paths.'
            gt_path = osp.join(gt_folder, gt_path)
            paths.append(dict([(f'{input_key}_path', input_path), (f'{gt_key}_path', gt_path)]))
    return paths
def paired_random_crop(img_gts, img_lqs, gt_patch_size, scale, gt_path=None):
    """Paired random crop. Support Numpy array and Tensor inputs.

    It crops lists of lq and gt images with corresponding locations.

    Args:
        img_gts (list[ndarray] | ndarray | list[Tensor] | Tensor): GT images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        img_lqs (list[ndarray] | ndarray): LQ images. Note that all images
            should have the same shape. If the input is an ndarray, it will
            be transformed to a list containing itself.
        gt_patch_size (int): GT patch size.  高质量图像的大小
        scale (int): Scale factor.
        gt_path (str): Path to ground-truth. Default: None.

    Returns:
        list[ndarray] | ndarray: GT images and LQ images. If returned results
            only have one element, just return ndarray.
    """

    if not isinstance(img_gts, list):
        img_gts = [img_gts]
    if not isinstance(img_lqs, list):
        img_lqs = [img_lqs]

    # determine input type: Numpy array or Tensor
    input_type = 'Tensor' if torch.is_tensor(img_gts[0]) else 'Numpy'

    if input_type == 'Tensor':
        h_lq, w_lq = img_lqs[0].size()[-2:]
        h_gt, w_gt = img_gts[0].size()[-2:]
    else:
        h_lq, w_lq = img_lqs[0].shape[0:2]
        h_gt, w_gt = img_gts[0].shape[0:2]

    lq_patch_size = gt_patch_size // scale  #低质量图的大小

    if h_gt != h_lq * scale or w_gt != w_lq * scale:
        raise ValueError(f'Scale mismatches. GT ({h_gt}, {w_gt}) is not {scale}x ',
                         f'multiplication of LQ ({h_lq}, {w_lq}).')
    if h_lq < lq_patch_size or w_lq < lq_patch_size:
        raise ValueError(f'LQ ({h_lq}, {w_lq}) is smaller than patch size '
                         f'({lq_patch_size}, {lq_patch_size}). '
                         f'Please remove {gt_path}.')

    # randomly choose top and left coordinates for lq patch
    top = random.randint(0, h_lq - lq_patch_size)
    left = random.randint(0, w_lq - lq_patch_size)

    # crop lq patch
    if input_type == 'Tensor':
        img_lqs = [v[:, :, top:top + lq_patch_size, left:left + lq_patch_size] for v in img_lqs]
    else:
        img_lqs = [v[top:top + lq_patch_size, left:left + lq_patch_size, ...] for v in img_lqs]

    # crop corresponding gt patch
    top_gt, left_gt = int(top * scale), int(left * scale)
    if input_type == 'Tensor':
        img_gts = [v[:, :, top_gt:top_gt + gt_patch_size, left_gt:left_gt + gt_patch_size] for v in img_gts]
    else:
        img_gts = [v[top_gt:top_gt + gt_patch_size, left_gt:left_gt + gt_patch_size, ...] for v in img_gts]
    if len(img_gts) == 1:
        img_gts = img_gts[0]
    if len(img_lqs) == 1:
        img_lqs = img_lqs[0]
    return img_gts, img_lqs

def img2tensor(imgs,bgr2rgb=True,float32=True):
    """Numpy array to tensor.

        Args:
            imgs (list[ndarray] | ndarray): Input images.
            bgr2rgb (bool): Whether to change bgr to rgb.
            float32 (bool): Whether to change to float32.

        Returns:
            list[tensor] | tensor: Tensor images. If returned results only have
                one element, just return tensor.
        """
    def _totensor(img,bgr2rgb,float32):
        if img.shape[2] ==3 and bgr2rgb:
            if img.dtype == 'float64':
                img = img.astype('float32')
            img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img.transpose((2,0,1)))   #c h w
        if float32:
            img = img.float()
        return img
    if isinstance(imgs,list):
        return [_totensor(img,bgr2rgb,float32) for img in imgs]
    else:
        return _totensor(imgs,bgr2rgb,float32)


def imfrombytes(content,flag='color',float32=False):
    """Read an image from bytes.
    Args:
        content (bytes): Image bytes got from files or other streams.
        flag (str): Flags specifying the color type of a loaded image,
            candidates are `color`, `grayscale` and `unchanged`.
        float32 (bool): Whether to change to float32., If True, will also norm
            to [0, 1]. Default: False.

    Returns:
        ndarray: Loaded image array.
    """
    img_np = np.frombuffer(content,np.uint8)
    imread_flags = {'color':cv2.IMREAD_COLOR,'grayscale':cv2.IMREAD_GRAYSCALE,'unchanged':cv2.IMREAD_UNCHANGED}
    img = cv2.imdecode(img_np,imread_flags[flag])
    if float32:
        img = img.astype(np.float32) / 255.
    return img
def augment(imgs,hflip=True,rotation=True,return_status=False):
    """Augment: horizontal flips OR rotate (0, 90, 180, 270 degrees).

    We use vertical flip and transpose for rotation implementation.
    All the images in the list use the same augmentation.

    Args:
        imgs (list[ndarray] | ndarray): Images to be augmented. If the input
            is an ndarray, it will be transformed to a list.
        hflip (bool): Horizontal flip. Default: True.
        rotation (bool): Ratotation. Default: True.
        return_status (bool): Return the status of flip and rotation.
            Default: False.

    Returns:
        list[ndarray] | ndarray: Augmented images and flows. If returned
            results only have one element, just return ndarray.

    """
    hflip = hflip and random.random() < 0.5   #变成随机
    vflip = rotation and random.random() < 0.5
    rot90 = rotation and random.random() < 0.5

    def _augment(img):
        if hflip:  # horizontal
            cv2.flip(img, 1, img)
        if vflip:  # vertical
            cv2.flip(img, 0, img)
        if rot90:
            img = img.transpose(1, 0, 2)
        return img

    if not isinstance(imgs, list):
        imgs = [imgs]
    imgs = [_augment(img) for img in imgs]
    if len(imgs) == 1:
        imgs = imgs[0]

    if return_status:
        return imgs, (hflip, vflip, rot90)
    else:
        return imgs
def imwrite(img,file_path,params=None,auto_mkdir=True):
    """Write image to file.

        Args:
            img (ndarray): Image array to be written.
            file_path (str): Image file path.
            params (None or list): Same as opencv's :func:`imwrite` interface.
            auto_mkdir (bool): If the parent folder of `file_path` does not exist,
                whether to create it automatically.

        Returns:
            bool: Successful or not.
        """
    if auto_mkdir:
        dir_name = os.path.abspath(os.path.dirname(file_path))
        os.makedirs(dir_name, exist_ok=True)
    ok = cv2.imwrite(file_path,img,params)
    if not ok:
        raise IOError('Failed to write image')
def tensor2img(tensor,rgb2bgr=True,out_type= np.uint8,min_max=(0,1)):
    """Convert torch Tensors into image numpy arrays.

        After clamping to [min, max], values will be normalized to [0, 1].

        Args:
            tensor (Tensor or list[Tensor]): Accept shapes:
                1) 4D mini-batch Tensor of shape (B x 3/1 x H x W);
                2) 3D Tensor of shape (3/1 x H x W);
                3) 2D Tensor of shape (H x W).
                Tensor channel should be in RGB order.
            rgb2bgr (bool): Whether to change rgb to bgr.
            out_type (numpy type): output types. If ``np.uint8``, transform outputs
                to uint8 type with range [0, 255]; otherwise, float type with
                range [0, 1]. Default: ``np.uint8``.
            min_max (tuple[int]): min and max values for clamp.

        Returns:
            (Tensor or list): 3D ndarray of shape (H x W x C) OR 2D ndarray of
            shape (H x W). The channel order is BGR.
        """
    if not (torch.is_tensor(tensor) or (isinstance(tensor, list) and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(f'input should be a tensor or a list of tensors.But got {type(tensor)}')
    if torch.is_tensor(tensor):
        tensor = tensor[0]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).float().detach().cpu().clamp(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])

        n_dim = _tensor.dim()
        if n_dim == 4:
            img_np = make_grid(_tensor, nrow=int(math.sqrt(_tensor.size(0))), normalize=False).numpy()
            img_np = img_np.transpose((1, 2, 0))
            if rgb2bgr:
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 3:
            img_np = _tensor.numpy()
            img_np = img_np.transpose((1, 2, 0))
            if img_np.shape[2] ==1:   #gray img
                img_np = np.squeeze(img_np,axis=2)
            else:
                if rgb2bgr:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
        elif n_dim == 2:
            img_np = _tensor.numpy()
        else:
            raise TypeError(f'input should be 4D, 3D or 2D tensor.But got {n_dim}')

        if out_type == np.uint8:
            img_np = (img_np *255.).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    if len(result) == 1:
        result = result[0]
    return result