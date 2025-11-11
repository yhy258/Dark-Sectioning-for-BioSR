import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

try:
    from dark_sectioning import (
        confirm_block_py,
        dehaze_fast2_py,
        get_data,
        separateHiLo_py,
    )
except ImportError:  # pragma: no cover - fallback when used as a module
    from .dark_sectioning import (  # type: ignore
        confirm_block_py,
        dehaze_fast2_py,
        get_data,
        separateHiLo_py,
    )


def run_single_experiment(
    target: str,
    cell_name: str,
    pixel_size: int,
    denoise: int,
    background: int,
    divide: float = 0.5,
    pad: int = 1,
    pad_size: int = 15,
    thres: float = 60.0,
    output_root: Optional[Path] = None,
) -> None:
    script_dir = Path(__file__).resolve().parent

    if target == "ER":
        gt_name = "GTSIM_level_01.mrc"
        micro_root = script_dir / "Dataset" / target
        cell_dir = micro_root / cell_name / "GTSIM"
    else:
        gt_name = "SIM_gt.mrc"
        micro_root = script_dir / "Dataset" / target
        cell_dir = micro_root / cell_name

    if not cell_dir.is_dir():
        raise FileNotFoundError(f"Cell directory not found: {cell_dir}")

    input_path = cell_dir / gt_name
    if not input_path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {input_path}")

    print("Dark Sectioning (single experiment) started...")
    print(f"Target={target}, Cell={cell_name}")
    print(f"pixel_size={pixel_size}, denoise={denoise}, background={background}")

    image_stack = get_data(str(input_path))
    if image_stack is None:
        raise RuntimeError(f"Failed to load image stack from {input_path}")

    if image_stack.ndim == 3:
        print("3D stack detected. Processing first slice (index 0) as 2D image.")
        image_raw = image_stack[0].astype(np.float64)
    elif image_stack.ndim == 2:
        image_raw = image_stack.astype(np.float64)
    else:
        raise ValueError(f"Unsupported image dimension: {image_stack.ndim}")

    img_min = image_raw.min()
    img_max = image_raw.max()
    image_norm = 255.0 * (image_raw - img_min) / (img_max - img_min + 1e-6)

    Nx0, Ny0 = image_norm.shape
    print(f"Original image size: (Nx0={Nx0}, Ny0={Ny0})")

    if Ny0 > Nx0:
        pad_diff = Ny0 - Nx0
        image_square = np.pad(
            image_norm, ((0, pad_diff), (0, 0)), mode="constant", constant_values=0
        )
    elif Ny0 < Nx0:
        pad_diff = Nx0 - Ny0
        image_square = np.pad(
            image_norm, ((0, 0), (0, pad_diff)), mode="constant", constant_values=0
        )
    else:
        image_square = image_norm

    Nx, Ny = image_square.shape
    print(f"Square padding size: (Nx={Nx}, Ny={Ny})")

    base_pad_h = int(np.floor(Nx / pad_size)) + 1
    base_pad_w = int(np.floor(Ny / pad_size)) + 1
    base_pad_width = ((base_pad_h, base_pad_h), (base_pad_w, base_pad_w))
    base_pad_mode = "symmetric" if pad == 1 else "constant"

    params = {
        "Nx": Nx,
        "Ny": Ny,
        "NA": 1.7,
        "emwavelength": 405,
        "pixelsize": pixel_size,
        "factor": 2,
    }

    if background == 1:
        deg_matrix = [6, 3, 1.2]
        dep_matrix = [3, 3, 2]
        hl_matrix = [1, 1, 1]
    else:
        deg_matrix = [6]
        dep_matrix = [3]
        hl_matrix = [1]

    image_iter = image_square.copy()
    pad_width = base_pad_width
    pad_mode = base_pad_mode

    for time in range(len(deg_matrix)):
        print(f"--- Iteration {time + 1} / {len(deg_matrix)} ---")

        if pad_mode == "symmetric":
            image_padded = np.pad(image_iter, pad_width, mode="symmetric")
        else:
            image_padded = np.pad(
                image_iter, pad_width, mode="constant", constant_values=0
            )

        params["Nx"], params["Ny"] = image_padded.shape
        deg = deg_matrix[time]
        dep = dep_matrix[time]
        hl = hl_matrix[time]

        print(f"    deg={deg}, dep={dep}, hl={hl}")

        Hi, Lo, lp, EL = separateHiLo_py(image_padded, params, deg, divide)
        block_size = confirm_block_py(params, lp)
        print(f"    Calculated block size: {block_size}x{block_size}")

        Lo_process = dehaze_fast2_py(Lo, 0.95, block_size, EL, dep, thres)
        result = Lo_process / hl + Hi

        start_h, start_w = base_pad_h, base_pad_w
        end_h, end_w = base_pad_h + Nx, base_pad_w + Ny

        result_crop = result[start_h:end_h, start_w:end_w]

        image_iter = result_crop
        params["Nx"], params["Ny"] = Nx, Ny

    result_final = image_iter

    if denoise == 1:
        print("Applying Gaussian noise removal...")
        result_final = gaussian_filter(result_final, sigma=1)

    if Nx != Nx0 or Ny != Ny0:
        result_final = result_final[:Nx0, :Ny0]
        print(f"Cropped to original size (Nx0={Nx0}, Ny0={Ny0}).")

    final_max = result_final.max()
    final_min = result_final.min()
    if (final_max - final_min) > 1e-6:
        final_image = (
            65535.0 * (result_final - final_min) / (final_max - final_min)
        ).astype(np.uint16)
    else:
        final_image = np.zeros_like(result_final, dtype=np.uint16)

    output_base = output_root or (script_dir / "output_single")
    output_root = output_base / target / cell_name
    config_dir_name = f"pixelsize_{pixel_size}_background_{background}_denoise_{denoise}"
    config_dir = output_root / config_dir_name
    config_dir.mkdir(parents=True, exist_ok=True)

    output_path_png = config_dir / "Dark_output_2D.png"
    output_path_tif = config_dir / "Dark_output_2D.tif"

    plt.imshow(final_image)
    plt.colorbar()
    plt.title("Dark Sectioning Result")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.savefig(output_path_png)
    plt.close()

    tifffile.imwrite(output_path_tif, final_image)
    print(f"Experiment completed: {output_path_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run dark sectioning for a single cell and parameter set."
    )
    parser.add_argument("--target", default="ER", help="Dataset target (e.g., ER, CCPs).")
    parser.add_argument("--cell", required=False, default="Cell_001", help="Cell folder name (e.g., Cell_001).")
    parser.add_argument(
        "--pixel-size", type=int, required=False, default=31.3, help="Pixel size value (e.g., 3000)."
    )
    parser.add_argument(
        "--denoise", type=int, choices=[0, 1], default=0, help="Enable Gaussian denoise."
    )
    parser.add_argument(
        "--background",
        type=int,
        choices=[0, 1],
        default=0,
        help="Background flag (aligns with MATLAB script).",
    )
    parser.add_argument(
        "--divide", type=float, default=0.5, help="Frequency division factor."
    )
    parser.add_argument("--pad", type=int, default=1, help="Padding mode selector.")
    parser.add_argument(
        "--pad-size", type=int, default=15, help="Padding size (see original script)."
    )
    parser.add_argument(
        "--thres", type=float, default=60.0, help="Threshold used for masking."
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Custom output root directory (defaults to <script_dir>/output_single).",
    )
    return parser.parse_args()


def main() -> None:
    #### We do not need to perform dark sectioning for other subsets (ER, F-actin, CCPs)
    #### since they didn't demonstrate the haze-like artifacts.
    #### If we employ the dark sectioning for other subsets, the quality of the results will be degraded (thickness would be too emphasized).
    args = parse_args()
    args.target = "Microtubules"
    args.cell = "Cell_001"
    args.pixel_size = 100
    args.denoise = 0
    args.background = 0
    args.divide = 0.5
    args.pad = 1
    args.pad_size = 15
    args.thres = 60.0
    args.output_root = None
    run_single_experiment(
        target=args.target,
        cell_name=args.cell,
        pixel_size=args.pixel_size,
        denoise=args.denoise,
        background=args.background,
        divide=args.divide,
        pad=args.pad,
        pad_size=args.pad_size,
        thres=args.thres,
        output_root=Path(args.output_root).resolve()
        if args.output_root is not None
        else None,
    )


if __name__ == "__main__":
    main()

