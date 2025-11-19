import os
import argparse
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Plot a single npy file to an image
# 从保存的npy矩阵绘制图像

def plot_npy_file(npy_path, out_path=None, vmin=None, vmax=None, cmap='viridis', figsize=(6,6), mask=None, dpi=150):
    arr = np.load(npy_path)
    if arr.ndim == 3 and arr.shape[-1] in (1, 2, 3, 4):
        arr = arr[..., 0]

    if out_path is None:
        out_path = os.path.splitext(npy_path)[0] + '.png'

    fig = plt.figure(figsize=figsize)
    ax = plt.axes()
    ax.set_axis_off()

    if mask is not None:
        masked = np.ma.masked_where(~mask, arr)
    else:
        masked = arr

    if vmin is None:
        try:
            vmin = float(np.nanmin(arr))
        except Exception:
            vmin = None
    if vmax is None:
        try:
            vmax = float(np.nanmax(arr))
        except Exception:
            vmax = None

    img = ax.imshow(masked, vmin=vmin, vmax=vmax, cmap=cmap)
    plt.tight_layout()
    plt.colorbar(img)
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()


def find_mask(folder):
    candidates = ['mask.npy', 'mask_full.npy', 'mask_bool.npy']
    for c in candidates:
        p = os.path.join(folder, c)
        if os.path.exists(p):
            m = np.load(p)
            return m.astype(bool)
    return None


def main():
    parser = argparse.ArgumentParser(description='Plot npy frames into PNGs with style similar to save_plots')
    parser.add_argument('-d', '--dir', type=str, default='results/3', help='Directory containing .npy files')
    parser.add_argument('--vmin', type=float, default=None, help='vmin for imshow')
    parser.add_argument('--vmax', type=float, default=None, help='vmax for imshow')
    parser.add_argument('--cmap', type=str, default='viridis', help='Colormap')
    parser.add_argument('--dpi', type=int, default=150, help='Output image DPI')
    parser.add_argument('--ext', type=str, default='png', help='Output image extension')
    parser.add_argument('--pattern', type=str, default='*Image_Frame_*.npy', help='Glob pattern to match npy files')
    parser.add_argument('--recursive', action='store_true', help='Recursively search directories')
    args = parser.parse_args()

    folder = args.dir
    if not os.path.isdir(folder):
        raise SystemExit(f"Directory not found: {folder}")

    mask = find_mask(folder)

    pattern = os.path.join(folder, '**', args.pattern) if args.recursive else os.path.join(folder, args.pattern)
    files = sorted(glob.glob(pattern, recursive=args.recursive))
    if not files:
        print('No .npy files found with pattern:', pattern)
        return

    for p in files:
        base = os.path.splitext(p)[0]
        out = base + '.' + args.ext
        file_folder = os.path.dirname(p)
        local_mask = mask
        if local_mask is None:
            local_mask = find_mask(file_folder)
        try:
            plot_npy_file(p, out_path=out, vmin=args.vmin, vmax=args.vmax, cmap=args.cmap, mask=local_mask, dpi=args.dpi)
            print('Saved', out)
        except Exception as e:
            print('Failed to plot', p, '->', e)


if __name__ == '__main__':
    main()
