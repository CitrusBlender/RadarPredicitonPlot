import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
# 读取文件夹下所有npz指标文件，画出每个指标的时序折线图并保存到fig_compare/时间戳/目录下。
# thresholds: 阈值列表，如 [16,32,64]
# param metrics_to_plot: 指定要画的指标名列表，None则自动识别
def plot_metrics_from_folder(folder, thresholds, metrics_to_plot=None):

    files = [f for f in os.listdir(folder) if f.endswith('.npz')]
    if not files:
        print("No npz files found.")
        return

    # 读取所有文件
    all_metrics = {}
    for f in files:
        data = np.load(os.path.join(folder, f))
        all_metrics[os.path.splitext(f)[0]] = {k: data[k] for k in data.files}

    # 自动识别所有指标名
    if metrics_to_plot is None:
        metrics_to_plot = set()
        for v in all_metrics.values():
            metrics_to_plot.update(v.keys())
        metrics_to_plot = list(metrics_to_plot)

    # 创建保存目录
    now_str = datetime.now().strftime("%Y%m%d%H%M")
    save_dir = os.path.join("fig_compare", now_str)
    os.makedirs(save_dir, exist_ok=True)

    # 单通道指标
    single_metrics = ['mae', 'mse', 'weighted_distance_loss']
    for metric in metrics_to_plot:
        if metric in single_metrics:
            plt.figure()
            for fname, v in all_metrics.items():
                if metric in v:
                    plt.plot(v[metric], label=fname)
            plt.xlabel('Frame')
            plt.ylabel(metric)
            plt.title(metric)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{metric}.png"))
            plt.close()

    # 多阈值指标
    multi_metrics = ['pod', 'far', 'csi']
    thresholds = list(thresholds)
    n_th = len(thresholds)
    th_labels = [f"gt{th}" for th in thresholds]

    for metric in metrics_to_plot:
        if metric in multi_metrics:
            for th_idx, th_label in enumerate(th_labels):
                plt.figure()
                for fname, v in all_metrics.items():
                    if metric in v:
                        arr = v[metric]  # shape: [T, n_th]
                        if arr.shape[1] != n_th:
                            print(f"Warning: {fname} {metric} shape mismatch.")
                            continue
                        plt.plot(arr[:, th_idx], label=fname)
                plt.xlabel('Frame')
                plt.ylabel(metric)
                plt.title(f"{metric}_{th_label}")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{metric}_{th_label}.png"))
                plt.close()
    print(f"All figures saved in {save_dir}")

plot_metrics_from_folder('./metrics2plot', thresholds=[16,32,64])