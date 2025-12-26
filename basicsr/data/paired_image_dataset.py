from torch.utils import data as data
from torchvision.transforms.functional import normalize

from  basicsr. data. data_utils import paired_paths_from_folder,paired_random_crop,imfrombytes,img2tensor,augment


class PairedImageDataset(data.Dataset):
    """Paired image dataset for image restoration.
        返回的是归一化的32位浮点数数据

        Read LQ (Low Quality, Low Resolution) and GT image pairs.
         'folder': Scan folders to generate paths.

        Args:
            opt (dict): Config for train datasets. It contains the following keys:
                dataroot_gt (str): Data root path for gt.
                dataroot_lq (str): Data root path for lq.
                io_backend (dict): IO backend type and other kwarg.
                filename_tmpl (str): Template for each filename. Note that the template excludes the file extension.
                    Default: '{}'. 用于文件名补充扩展
                gt_size (int): Cropped patched size for gt patches.
                use_hflip (bool): Use horizontal flips.
                use_rot (bool): Use rotation (use vertical flip and transposing h and w for implementation).
                scale (bool): Scale, which will be added automatically.
                phase (str): 'train' or 'val'.
        """
    def __init__(self, opt):
        super(PairedImageDataset, self).__init__()
        self.opt = opt
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.gt_folder = opt['dataroot_gt']
        self.lq_folder = opt['dataroot_lq']
        if 'filename_tmpl' in opt:
            self.filename_tmpl = opt['filename_tmpl']
        else:
            self.filename_tmpl = '{}'
        self.paths = paired_paths_from_folder([self.lq_folder, self.gt_folder],['lq','gt'],self.filename_tmpl)
    def __getitem__(self, index):
        scale =self.opt['scale']
        # Load gt and lq images. Dimension order: HWC; channel order: BGR;
        gt_path = self.paths[index]['gt_path']
        lq_path = self.paths[index]['lq_path']
        #读取文件
        img_gt = imfrombytes(open(gt_path, 'rb').read(),float32=True)
        img_lq = imfrombytes(open(lq_path, 'rb').read(),float32=True)
        # augmentation for training
        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            #随机裁剪
            img_gt,img_lq =paired_random_crop(img_gt,img_lq,gt_size,scale,gt_path)
            #flip,rotation
            img_gt,img_lq = augment([img_gt,img_lq],self.opt['use_hflip'],self.opt['use_rot'])
        ## crop the unmatched GT images during validation or testing, especially for SR benchmark datasets
        if self.opt['phase'] != 'train':
            img_gt = img_gt[0:img_lq.shape[0]*scale,0:img_lq.shape[1]*scale,:]
        # BGR to RGB, HWC to CHW, numpy to tensor
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)
        # normalize
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        return {'lq': img_lq, 'gt': img_gt, 'lq_path': lq_path, 'gt_path': gt_path}

    def __len__(self):
        return len(self.paths)