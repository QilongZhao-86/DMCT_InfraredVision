"""Run qualitative thermal-depth inference from the uploaded NG checkpoint.

This uses the saved full-model core tensors to satisfy the repository's
Depth-Anything base-checkpoint bootstrap, then runs the repository's model
builder and preprocessing path. No dummy ground truth or metrics are created.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from test_ir import build_config, build_model, fix_random_seed, infer
from zoedepth.utils.misc import colorize


def prepare_bootstrap(checkpoint_path: Path, bootstrap_path: Path) -> tuple[int, int]:
    """Extract the trained DPT core state from the full checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    prefix = "core.core."
    core_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not core_state:
        raise RuntimeError("Checkpoint contains no core.core.* tensors; refusing random initialization.")
    if "depth_head_extra.projects.0.weight" not in core_state:
        raise RuntimeError("Checkpoint lacks the extra depth branch; refusing incomplete model initialization.")
    bootstrap_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(core_state, bootstrap_path)
    epoch = int(checkpoint.get("epoch", -1))
    tensor_count = len(core_state)
    del checkpoint, state, core_state
    return epoch, tensor_count


def normalize_thermal(path: Path) -> np.ndarray:
    image = imageio.imread(path).astype(np.float32)
    if image.ndim == 3:
        image = image[..., 0]
    image /= 65535.0 if float(image.max()) > 255 else 255.0
    lo, hi = np.percentile(image, (2, 98))
    image = np.clip((image - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return image.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means all available inputs")
    args = parser.parse_args()

    root = args.root.resolve()
    checkpoint_path = root / "best.pt"
    image_dir = root / "img_left"
    output_dir = args.output.resolve()
    prediction_dir = output_dir / "predictions"
    visualization_dir = output_dir / "colorized"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    visualization_dir.mkdir(parents=True, exist_ok=True)

    epoch, core_tensors = prepare_bootstrap(
        checkpoint_path,
        root / "checkpoints" / "depth_anything_vitl14.pth",
    )
    print(f"[Checkpoint] {checkpoint_path}", flush=True)
    print(f"[Checkpoint] saved_epoch={epoch}, extracted_core_tensors={core_tensors}", flush=True)

    cli = SimpleNamespace(
        batch_size=1,
        workers=0,
        seed=43,
        input_height=352,
        input_width=1280,
        ckpt_path=str(checkpoint_path),
        image_dir=str(image_dir),
        gt_dir="not_used_for_qualitative_inference",
        save_dir=str(output_dir),
        min_depth=1e-3,
        max_depth=80.0,
        min_depth_eval=1e-3,
        max_depth_eval=80.0,
        gt_scale=256.0,
        auto_scale_nir=True,
        rearr_nir=False,
        resize_to_input=False,
    )
    config = build_config(cli)
    fix_random_seed(cli.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("A CUDA device is required for this large model; no inference was started.")
    print(f"[Device] {device} | {torch.cuda.get_device_name(0)}", flush=True)

    model = build_model(config).to(device).eval()
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if args.limit > 0:
        image_paths = image_paths[:args.limit]
    if not image_paths:
        raise RuntimeError(f"No input images found in {image_dir}")

    csv_path = output_dir / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "height", "width", "pred_min", "pred_max"])
        writer.writeheader()
        for index, image_path in enumerate(image_paths, 1):
            source = normalize_thermal(image_path)
            height, width = source.shape
            tensor = torch.from_numpy(source).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
            with torch.inference_mode():
                prediction = infer(model, tensor)
                if prediction.shape[-2:] != (height, width):
                    prediction = F.interpolate(
                        prediction,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )
            depth = prediction[0, 0].float().cpu().numpy()
            stem = image_path.stem
            np.save(prediction_dir / f"{stem}_pred.npy", depth)
            colored = colorize(depth, vmin=cli.min_depth_eval, vmax=cli.max_depth_eval, cmap="jet")
            Image.fromarray(np.asarray(colored).astype(np.uint8)).save(visualization_dir / f"{stem}_pred.png")
            writer.writerow({
                "image": image_path.name,
                "height": height,
                "width": width,
                "pred_min": float(np.nanmin(depth)),
                "pred_max": float(np.nanmax(depth)),
            })
            f.flush()
            if index == 1 or index % 25 == 0 or index == len(image_paths):
                print(f"[Progress] {index}/{len(image_paths)}: {image_path.name}", flush=True)

    (output_dir / "README.txt").write_text(
        "Qualitative-only inference from the uploaded NG checkpoint.\n"
        "No paired ground-truth depth was available in the uploaded folder;\n"
        "therefore this run reports no quantitative metrics.\n"
        f"Checkpoint epoch metadata: {epoch}.\n",
        encoding="utf-8",
    )
    print(f"[Done] Results saved under {output_dir}", flush=True)


if __name__ == "__main__":
    main()
