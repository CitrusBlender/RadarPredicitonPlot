import torch
from typing import List, Tuple, Dict
import numpy as np
import torch.nn.functional as F

### TianYuan 20250615
### 评估函数库

### 1. MAE (Mean Absolute Error)   
### 2. MSE (Mean Squared Error)
### 3. POD, FAR, CSI (Probability of Detection, False Alarm Rate, Critical Success Index)
### 4. SSIM (Structural Similarity Index)
### 5. Weighted Distance Loss
### 6. PSD (Power Spectral Density)

### support np.ndarray input 20250616

def _to_tensor(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x

def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x

def _ensure_tensor(x):

    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
    return x
# pool_size 为池化核大小，None表示不池化，一般设置为(4, 4)

def mae(pred, target, pool_size=None):
    pred = _ensure_tensor(pred).float()
    target = _ensure_tensor(target).float()
    pred = _maybe_pool(pred, pool_size)
    target = _maybe_pool(target, pool_size)
    # return torch.mean(torch.abs(pred - target))
    return torch.mean(torch.abs(pred - target))
def mse(pred, target, pool_size=None):
    pred = _ensure_tensor(pred).float()
    target = _ensure_tensor(target).float()
    pred = _maybe_pool(pred, pool_size)
    target = _maybe_pool(target, pool_size)
    tmp=(pred - target) ** 2
    return torch.mean(tmp)
# POD\FAT\CSI (Probability of Detection, False Alarm Rate, Critical Success Index),e.g thresholds=[16, 32, 64]表示0-16, 16-32, 32-64的范围
def pod_far_csi(pred, target, thresholds, pool_size=None):
    pred = _ensure_tensor(pred).float()
    target = _ensure_tensor(target).float()
    pred = _maybe_pool(pred, pool_size)
    target = _maybe_pool(target, pool_size)
    return _pod_far_csi_impl(pred, target, thresholds)
# SSIM (Structural Similarity Index)
def ssim(pred, target, pool_size=None, window_size=11, C1=0.01**2, C2=0.03**2):
    pred = _ensure_tensor(pred).float()
    target = _ensure_tensor(target).float()
    pred = _maybe_pool(pred, pool_size)
    target = _maybe_pool(target, pool_size)
    return _ssim_impl(pred, target, window_size=window_size, C1=C1, C2=C2)
# 加权距离损失
def weighted_distance_loss(pred, target, weight=None, weight_max=24.0, pool_size=None):
    pred = _ensure_tensor(pred).float()
    target = _ensure_tensor(target).float()
    pred = _maybe_pool(pred, pool_size)
    target = _maybe_pool(target, pool_size)
    if weight is not None:
        weight = _ensure_tensor(weight).float()
    return _weighted_distance_loss_impl(pred, target, weight, weight_max)




# -----------------------------------------------------------------------------
# POD, FAR, CSI计算部
def _pod_far_csi_impl(pred, target, thresholds):
    ranges = _get_threshold_ranges(thresholds)
    pod_list, far_list, csi_list = [], [], []
    for low, high in ranges:
        pred_mask = _threshold_mask(pred, low, high)
        target_mask = _threshold_mask(target, low, high)
        hits = (pred_mask & target_mask).sum().item()
        misses = (~pred_mask & target_mask).sum().item()
        false_alarms = (pred_mask & ~target_mask).sum().item()
        pod = hits / (hits + misses) if (hits + misses) > 0 else 0.0
        far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else 0.0
        csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0.0
        pod_list.append(pod)
        far_list.append(far)
        csi_list.append(csi)
    return {'POD': pod_list, 'FAR': far_list, 'CSI': csi_list}
# SSIM计算部
def _ssim_impl(pred, target, window_size=11, C1=0.01**2, C2=0.03**2):
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([np.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss/gauss.sum()
    channel = 1
    window = gaussian(window_size, 1.5).unsqueeze(1) @ gaussian(window_size, 1.5).unsqueeze(0)
    window = window / window.sum()
    window = window.to(pred.device).unsqueeze(0).unsqueeze(0)
    mu1 = F.conv2d(pred.unsqueeze(1), window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(target.unsqueeze(1), window, padding=window_size//2, groups=channel)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(pred.unsqueeze(1) ** 2, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target.unsqueeze(1) ** 2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d((pred.unsqueeze(1) * target.unsqueeze(1)), window, padding=window_size//2, groups=channel) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()
# 权重距离损失
def _weighted_distance_loss_impl(pred, target, weight=None, weight_max=24.0):
    # 与 loss.py 中 grid_cell_regularizer 保持一致，分别对 target 和 pred 计算权重
    # weights_pos: 针对漏报（target为主），weights_neg: 针对虚报（pred为主）
    weights_pos = torch.clamp(target+1.0, max=weight_max)
    weights_neg = torch.clamp(pred+1.0, max=weight_max)

    # False negatives: target > pred
    diff_fn = torch.clamp(target - pred, min=0.0)
    weighted_fn = diff_fn * weights_pos
    sum_fn = torch.mean(weighted_fn)

    # False positives: pred > target
    diff_fp = torch.clamp(pred - target, min=0.0)
    weighted_fp = diff_fp * weights_neg
    sum_fp = torch.mean(weighted_fp)
    # 总损失为两者均值
    test = torch.abs(pred - target) * weights_pos
    max = test.max()
    loss = torch.mean(torch.abs(pred - target) * weights_pos)
    if loss<0:
        print("weighted_distance_loss: loss is negative!",loss)
        print('target:',target.min(), target.max())
    return loss
# 是否调用池化操作
def _maybe_pool(x: torch.Tensor, pool_size: int = None) -> torch.Tensor:
    if pool_size is not None and pool_size > 1:
        if x.dim() == 3:
            # (H, W, C) -> (1, C, H, W)
            x = x.permute(2, 0, 1).unsqueeze(0)
            x = F.max_pool2d(x, kernel_size=pool_size, stride=pool_size)
            x = x.squeeze(0).permute(1, 2, 0)  # (C, H, W) -> (H, W, C)
        elif x.dim() == 4:
            # (N, H, W, C) -> (N, C, H, W)
            x = x.permute(0, 3, 1, 2)
            x = F.max_pool2d(x, kernel_size=pool_size, stride=pool_size)
            x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        else:
            # fallback: do nothing
            pass
    return x
# 阈值分级掩码
def _threshold_mask(data: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return (data >= low) & (data < high)

# 阈值范围获取
def _get_threshold_ranges(thresholds: List[float]) -> List[Tuple[float, float]]:
    thresholds = sorted(thresholds)
    ranges = []
    for t in thresholds:
        ranges.append((t, float('inf')))
    return ranges


# a=[1, 2, 1, 4, 5, 6, 7, 8, 9, 10]
# b=[1,0,1,0,1,0,1,0,1,0]
# pods= pod_far_csi(a, b, thresholds=[2, 4, 6])