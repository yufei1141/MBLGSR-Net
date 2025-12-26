import torch
from collections import OrderedDict   #OrderedDict 用于按插入顺序保存键值对，保证输出数据的顺序。它是一个有序的字典。
from os import  path as osp

from tqdm import tqdm
from torch import nn as nn
from torch.nn import functional as F


from basicsr.model_zoo import build_network
from basicsr.matrics.psnr_ssim import calculate_psnr,calculate_ssim
from logger import get_root_logger
from basicsr.data.data_utils import imwrite, tensor2img
from basicsr.models.base_model import BaseModel

class SRBaseModel(BaseModel):
    """Base SR model for single image super-resolution."""
    def __init__(self, opt):
        super().__init__(opt)

        #define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)    #Print the str and parameter number of a network

        #加载预训练模型
        load_path = self.opt['pth_path'].get('pretrain_network', None)
        if load_path is not None:
            self.load_network(self.net_g, load_path, self.opt['pth_path'].get('strict_load', True))
        if self.is_train:
            self.init_training_settings()
    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        self.ema_decay = train_opt.get('ema_decay', 0)   #默认不使用EMA
        if self.ema_decay > 0:                            #如果在训练中使用了ＥＭＡ
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            # load pretrained model
            load_path = self.opt['pth_path'].get('pretrain_network_g', None)
            if load_path is not None:
                self.load_network(self.net_g_ema, load_path, self.opt['pth_path'].get('strict_load_g', True), 'params_ema')
            else:
                self.model_ema(0)  # copy net_g weight
            self.net_g_ema.eval()

        # 定义损失函数
        cri_pix_cfg = train_opt['pixel_opt']
        if cri_pix_cfg['type'] == 'nn.L1Loss':
            self.cri_pix = nn.L1Loss()
        elif cri_pix_cfg['type'] == 'nn.MSELoss':
            self.cri_pix = nn.MSELoss()
        else:
            raise NotImplementedError(f"Loss type {cri_pix_cfg['type']} is not supported.")


        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()
    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')

        optim_type = train_opt['optim_g'].pop('type')   #一般使用Adam
        self.optimizer_g = self.get_optimizer(optim_type, optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        l_total = 0
        loss_dict = OrderedDict()
        # pixel loss
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)   #计算像素损失
            l_total += l_pix
            loss_dict['l_pix'] = l_pix

        l_total.backward()    #反向传播
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        B, C, h, w = self.lq.size()
        scale = self.opt.get('scale', 2)
        block_size = 256 // scale
        overlap = 10
        stride = block_size - overlap * 2  # 有效部分为 236x236


        # padding 确保边界能被采样到（右边/下边可能不足一整块）
        pad_h = (stride - (h - block_size)) % stride if h > block_size else max(0, block_size - h)
        pad_w = (stride - (w - block_size)) % stride if w > block_size else max(0, block_size - w)
        img = F.pad(self.lq, (0, pad_w, 0, pad_h), mode='reflect')
        _, _, H, W = img.size()

        out_H, out_W = H * scale, W * scale
        output_sum = torch.zeros((1, C, out_H, out_W), dtype=torch.float32).to(img.device)
        output_count = torch.zeros((1, 1, out_H, out_W), dtype=torch.float32).to(img.device)

        self.net_g.eval()
        with torch.no_grad():
            for top in range(0, H - block_size + 1, stride):
                for left in range(0, W - block_size + 1, stride):
                    patch = img[:, :, top:top + block_size, left:left + block_size]
                    out_patch = self.net_g(patch)

                    out_top = top * scale
                    out_left = left * scale
                    out_bottom = out_top + block_size * scale
                    out_right = out_left + block_size * scale

                    output_sum[:, :, out_top:out_bottom, out_left:out_right] += out_patch
                    output_count[:, :, out_top:out_bottom, out_left:out_right] += 1

            output = output_sum / output_count

            # 去掉 padding
            valid_h = h * scale
            valid_w = w * scale
            self.output = output[:, :, 0:valid_h, 0:valid_w]

        self.net_g.train()

        #补足
    def test_selfensemble(self):
        # 这段代码实现了一个图像重建网络的自我集成（Self-ensemble）方法，在推理阶段通过数据增强来提升最终的重建质量。
        # 该方法通过对图像进行多种变换（如垂直翻转、水平翻转、旋转等），使用多个变换后的图像进行预测，然后对预测结果进行合并。
        # 8 augmentations
        # modified from https://github.com/thstkdgus35/EDSR-PyTorch

        def _transform(v, op):
            # if self.precision != 'single': v = v.float()
            v2np = v.data.cpu().numpy()
            if op == 'v':
                tfnp = v2np[:, :, :, ::-1].copy()  #垂直翻转
            elif op == 'h':
                tfnp = v2np[:, :, ::-1, :].copy()  #水平翻转
            elif op == 't':
                tfnp = v2np.transpose((0, 1, 3, 2)).copy()  #旋转

            ret = torch.Tensor(tfnp).to(self.device)
            # if self.precision == 'half': ret = ret.half()

            return ret

        # prepare augmented data
        lq_list = [self.lq]
        for tf in 'v', 'h', 't':
            lq_list.extend([_transform(t, tf) for t in lq_list])

        # inference
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                out_list = [self.net_g_ema(aug) for aug in lq_list]
        else:   #使用常规的主网络 self.net_g 进行推理
            self.net_g.eval()
            with torch.no_grad():
                out_list = [self.net_g(aug) for aug in lq_list]   #将每个增强后的图像传入网络，得到预测结果，保存在 out_list 中。
            self.net_g.train()

        # merge results  对所有的增强结果进行反向变换，合并为一个图像。
        for i in range(len(out_list)):
            if i > 3:
                out_list[i] = _transform(out_list[i], 't')
            if i % 4 > 1:
                out_list[i] = _transform(out_list[i], 'h')
            if (i % 4) % 2 == 1:
                out_list[i] = _transform(out_list[i], 'v')
        output = torch.cat(out_list, dim=0)

        self.output = output.mean(dim=0, keepdim=True)

    def validation(self, dataloader, current_iter, tb_logger, save_img):
        #用于在训练过程中、或者评估过程中验证模型性能
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metric') is not None
        use_pbar = self.opt['val'].get('pbar', False)   #判断是否使用进度条（pbar），用于在验证过程中显示进度条。

        if with_metrics:
            if not hasattr(self, 'metric_results'):  # only execute in the first run
                self.metric_results = {metric: 0 for metric in self.opt['val']['metric'].keys()}   #初始化一个字典 self.metric_results，存储不同指标的初始值。指标名来自 self.opt['val']['metrics'] 配置项。
            # initialize the best metric results for each dataset_name (supporting multiple validation datasets)
            self._initialize_best_matric_result(dataset_name)   #调用此方法为每个数据集初始化最佳指标结果，这个函数在basemodel实现了
        # zero self.metric_results
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.metric_results}   #清零指标

        metric_data = dict()
        if use_pbar:  #京都条
            pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):   #处理验证集
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)   #将数据输入网络模型，准备进行推理。
            self.test()

            visuals = self.get_current_visuals()   #get_current_visuals：获取当前图像的可视化结果，包括网络输出（result）等。
            sr_img = tensor2img([visuals['result']])
            metric_data['img'] = sr_img
            if 'gt' in visuals:
                gt_img = tensor2img([visuals['gt']])
                metric_data['img2'] = gt_img
                del self.gt

            # tentative for out of GPU memory    清理内存
            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:  #是否保存生成的超分图像
                if self.opt['is_train']:
                    save_img_path = osp.join(self.opt['val']['visualization_file'], img_name,
                                             f'{img_name}_{current_iter}.png')
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(self.opt['val']['visualization_file'], dataset_name,
                                                 f'{img_name}_{self.opt["val"]["suffix"]}.png')
                    else:
                        save_img_path = osp.join(self.opt['val']['visualization_file'], dataset_name,
                                                 f'{img_name}_{self.opt["name"]}.png')
                imwrite(sr_img, save_img_path)

            if with_metrics:
                # calculate metrics
                for name, opt_ in self.opt['val']['metric'].items():
                    if name=='psnr':
                        self.metric_results[name] += calculate_psnr(metric_data['img'],metric_data['img2'], crop_border=opt_['crop_border'],test_y_channel=opt_['test_y_channel'])
                    elif name=='ssim':
                        self.metric_results[name] += calculate_ssim(metric_data['img'],metric_data['img2'], crop_border=opt_['crop_border'],test_y_channel=opt_['test_y_channel'])
                    else:
                        raise "with out impliment matric"
            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')
        if use_pbar:
            pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():   #计算该数据集的平均PSNR
                self.metric_results[metric] /= (idx + 1)
                # update the best metric result
                self._update_best_metric_result(dataset_name, metric, self.metric_results[metric], current_iter)

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):   #负责记录并显示在验证阶段计算的指标值，并在日志中输出这些信息
        log_str = f'Validation {dataset_name}\n'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
            if hasattr(self, 'best_metric_results'):
                log_str += (f'\tBest: {self.best_metric_results[dataset_name][metric]["val"]:.4f} @ '
                            f'{self.best_metric_results[dataset_name][metric]["iter"]} iter')
            log_str += '\n'

        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{dataset_name}/{metric}', value, current_iter)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()   #通过 .detach().cpu() 将其从计算图中分离并转移到 CPU 上，便于后续处理。
        out_dict['result'] = self.output.detach().cpu()

        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):   #该方法用于保存网络的状态，包括当前的生成网络
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, net_label=self.opt['name'], current_iter=current_iter)
        self.save_training_state(self.net_g,epoch, current_iter)
    def resume_training_include_param(self, resume_state):
        self.resume_training(resume_state=resume_state, net=self.net_g)