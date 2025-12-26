import cv2
import numpy as np

def _convert_input_type_range(img):
    """Convert the type and range of the input image.

       It converts the input image to np.float32 type and range of [0, 1].
       It is mainly used for pre-processing the input image in colorspace
       conversion functions such as rgb2ycbcr and ycbcr2rgb.

       Args:
           img (ndarray): The input image. It accepts:
               1. np.uint8 type with range [0, 255];
               2. np.float32 type with range [0, 1].

       Returns:
           (ndarray): The converted image with type of np.float32 and range of
               [0, 1].
       """
    img_type = img.dtype
    img = img.astype(np.float32)
    if img_type == np.float32:
        pass
    elif img_type == np.uint8:
        img /= 255.0
    else:
        raise TypeError(f'Unsupported image type {img_type}.')
    return img
def _convert_output_type_range(img, dst_type):
    """Convert the type and range of the image according to dst_type.
        转换成目标数据类型，输入img范围为【0，255】
    It converts the image to desired type and range. If `dst_type` is np.uint8,
    images will be converted to np.uint8 type with range [0, 255]. If
    `dst_type` is np.float32, it converts the image to np.float32 type with
    range [0, 1].
    It is mainly used for post-processing images in colorspace conversion
    functions such as rgb2ycbcr and ycbcr2rgb.

    Args:
        img (ndarray): The image to be converted with np.float32 type and
            range [0, 255].
        dst_type (np.uint8 | np.float32): If dst_type is np.uint8, it
            converts the image to np.uint8 type with range [0, 255]. If
            dst_type is np.float32, it converts the image to np.float32 type
            with range [0, 1].

    Returns:
        (ndarray): The converted image with desired type and range.
    """
    if dst_type not in (np.uint8, np.float32):
        raise TypeError(f'The dst_type should be np.float32 or np.uint8, but got {dst_type}')
    if dst_type == np.uint8:
        img = img.round()
    else:
        img /= 255.
    return img.astype(dst_type)
def bgr2ycbcr(img,y_only=False):
    """Convert a BGR image to YCbCr image.
    Args:
        img (ndarray): The input image. It accepts:
            1. np.uint8 type with range [0, 255];
            2. np.float32 type with range [0, 1].
        y_only (bool): Whether to only return Y channel. Default: False.

    Returns:
        ndarray: The converted YCbCr image. The output image has the same type
            and range as input image.
    """
    img_type = img.dtype    #输入为0-1的float32
    img = _convert_input_type_range(img)   #转换为【0，1】的float32
    if y_only:
        out_img = np.dot(img,[24.966, 128.553, 65.481]) + 16.0
    else:
        out_img = np.matmul(   #同时计算ycbcr
            img, [[24.966, 112.0, -18.214], [128.553, -74.203, -93.786], [65.481, -37.797, 112.0]]) + [16, 128, 128]
    out_img =_convert_output_type_range(out_img,img_type)  #
    return out_img
def reorder_img(img,input_order='HWC'):
    """Reorder images to 'HWC' order.

        If the input_order is (h, w), return (h, w, 1);
        If the input_order is (c, h, w), return (h, w, c);
        If the input_order is (h, w, c), return as it is.

        Args:
            img (ndarray): Input image.
            input_order (str): Whether the input order is 'HWC' or 'CHW'.
                If the input image shape is (h, w), input_order will not have
                effects. Default: 'HWC'.

        Returns:
            ndarray: reordered image.
        """
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. input_order must be "HWC" or "CHW"')
    if len(img.shape) == 2:
        img = img[...,None]
    if input_order == 'CHW':
        img = img.transpose(1, 2, 0)
    return img
def bgr_to_y_channel(img):
    """Change to Y channel of YCbCr.

       Args:
           img (ndarray): Images with range [0, 255].

       Returns:
           (ndarray): Images with range [0, 255] (float type) without round.
       """
    img = img.astype(np.float32) /255.

    if img.ndim ==3 and img.shape[2] == 3:
        img = bgr2ycbcr(img,y_only =True)
        img = img[...,None]
    return img*255.

def calculate_psnr(img1,img2,crop_border,input_order='HWC',test_y_channel=False,**kwargs):
    """
    Args:
        img (ndarray): Images with range [0, 255].
        img2 (ndarray): Images with range [0, 255].
        crop_border (int): Cropped pixels in each edge of an image. These
            pixels are not involved in the PSNR calculation.
        input_order (str): Whether the input order is 'HWC' or 'CHW'.
            Default: 'HWC'.
        test_y_channel (bool): Test on Y channel of YCbCr. Default: False.

    Returns:
        float: psnr result.
    """
    assert img1.shape == img2.shape ,(f'Image shapes are different,img1.shape: {img1.shape}, img1.shape:{img2.shape}.')
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')
    img1 = reorder_img(img1,input_order=input_order)
    img2 = reorder_img(img2,input_order=input_order)


    img1 =img1.astype(np.float64)     #转换成64位浮点数以计算出更准确的PSNR
    img2 =img2.astype(np.float64)

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border,...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border,...]

    if test_y_channel:
        img1 = bgr_to_y_channel(img1)
        img2 = bgr_to_y_channel(img2)

    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return float('inf')
    return 20. * np.log10(255. /np.sqrt(mse))
def _ssim(img1,img2):
    """Calculate SSIM (structural similarity) for one channel images.
        单通道图像的结构相似性（SSIM, Structural Similarity Index） 计算
        It is called by func:`calculate_ssim`.

        Args:
            img (ndarray): Images with range [0, 255] with order 'HWC'.
            img2 (ndarray): Images with range [0, 255] with order 'HWC'.

        Returns:
            float: ssim result.
        """
    c1 = (0.01 * 255)**2
    c2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)  #生成一维高斯核
    window = np.outer(kernel, kernel.transpose())       #将一维高斯核扩展为2维高斯核 核大小为 11x11，标准差为 1.5

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]   #计算局部均值
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2       #均值平方
    mu2_sq = mu2**2
    mu1_mu2 = mu1*mu2     #均值平方
    sigma1_sq = cv2.filter2D(img1**2,-1, window)[5:-5, 5:-5]-mu1_sq    #计算局部方差
    sigma2_sq = cv2.filter2D(img2**2,-1, window)[5:-5, 5:-5]-mu2_sq
    sigma12 = cv2.filter2D(img1*img2,-1, window)[5:-5, 5:-5]-mu1_mu2   #计算协方差

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()     #取 SSIM 映射图的均值，作为整幅图像的 SSIM 值。
def calculate_ssim(img1,img2,crop_border,input_order='HWC',test_y_channel=False,**kwargs):
    """Calculate SSIM (structural similarity).

        Ref:
        Image quality assessment: From error visibility to structural similarity

        The results are the same as that of the official released MATLAB code in
        https://ece.uwaterloo.ca/~z70wang/research/ssim/.

        For three-channel images, SSIM is calculated for each channel and then
        averaged.

        Args:
            img (ndarray): Images with range [0, 255].
            img2 (ndarray): Images with range [0, 255].
            crop_border (int): Cropped pixels in each edge of an image. These
                pixels are not involved in the SSIM calculation.
            input_order (str): Whether the input order is 'HWC' or 'CHW'.
                Default: 'HWC'.
            test_y_channel (bool): Test on Y channel of YCbCr. Default: False.

        Returns:
            float: ssim result.
        """
    assert img1.shape == img2.shape, (f'Image shapes are different,img1.shape: {img1.shape}, img1.shape:{img2.shape}.')
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')
    img1 = reorder_img(img1,input_order=input_order)
    img2 = reorder_img(img2,input_order=input_order)
    img1 =img1.astype(np.float64)
    img2 =img2.astype(np.float64)

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border,...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border,...]
    if test_y_channel:
        img1 = bgr_to_y_channel(img1)
        img2 = bgr_to_y_channel(img2)
    ssims = []
    for i in range(img1.shape[2]):
        ssims.append(_ssim(img1[:,:,i],img2[:,:,i]))
    return np.array(ssims).mean()


