import argparse
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font_path = "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"
font_manager.fontManager.addfont(font_path)
prop = font_manager.FontProperties(fname=font_path)

def draw_colorbar(out_path, vmin, vmax, cmap_name, label):
    fig = plt.figure(figsize=(10, 1.2))
    ax = fig.add_axes([0.05, 0.4, 0.9, 0.3])

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)

    cb = plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax,
        orientation="horizontal"
    )

    cb.set_label(label, fontsize=20, fontproperties=prop)

    for tick in cb.ax.get_xticklabels():
        tick.set_fontproperties(prop)
        tick.set_fontsize(14)

    plt.savefig(out_path, dpi=1000, bbox_inches="tight", pad_inches=0.1)
    plt.close()

def main():
    parser = argparse.ArgumentParser()

    # depth
    parser.add_argument("--depth_min", type=float, default=0.0)
    parser.add_argument("--depth_max", type=float, default=80.0)

    # error
    parser.add_argument("--error_max", type=float, default=0.5)

    parser.add_argument("--out_dir", type=str, default="./colorbars")

    parser.add_argument("--depth_cmap", type=str, default="magma")
    parser.add_argument("--error_cmap", type=str, default="jet")

    args = parser.parse_args()

    import os
    os.makedirs(args.out_dir, exist_ok=True)

    # ===== depth colorbar =====
    draw_colorbar(
        out_path=f"{args.out_dir}/depth_colorbar.png",
        vmin=args.depth_min,
        vmax=args.depth_max,
        cmap_name=args.depth_cmap,
        label="Depth"
    )

    # ===== error colorbar =====
    draw_colorbar(
        out_path=f"{args.out_dir}/error_colorbar.png",
        vmin=0.0,
        vmax=args.error_max,
        cmap_name=args.error_cmap,
        label="Relative Error"
    )

    print("Done. Saved in:", args.out_dir)


if __name__ == "__main__":
    main()