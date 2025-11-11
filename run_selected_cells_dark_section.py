from itertools import product
from pathlib import Path
from typing import Iterable, Sequence

from .run_single_dark_section import run_single_experiment

#### We do not need to perform dark sectioning for other subsets (ER, F-actin, CCPs)
#### since they didn't demonstrate the haze-like artifacts.
#### If we employ the dark sectioning for other subsets, the quality of the results will be degraded (thickness would be too emphasized).
TARGET = "Microtubules"
TARGET_CELLS: Sequence[str] = ("Cell_001", "Cell_011", "Cell_021", "Cell_031", "Cell_041")
PIXEL_SIZES: Sequence[float] = (1000, 3000, 5000, 7000, 10000, 20000)
DENOISE_VALUES: Sequence[int] = (0, 1)
BACKGROUND_VALUES: Sequence[int] = (0, 1)
DIVIDE: float = 0.5
PAD: int = 1
PAD_SIZE: int = 15
THRES: float = 60.0
OUTPUT_ROOT_NAME = "output_selected"


def existing_cells(cells: Iterable[str], micro_root: Path) -> list[str]:
    existing = []
    for cell in cells:
        cell_dir = micro_root / cell / "GTSIM"
        if not cell_dir.is_dir():
            print(f"[Skipped] Cell directory not found: {cell_dir}")
            continue
        gt_path = cell_dir / "GTSIM_level_01.mrc"
        if not gt_path.exists():
            print(f"[Skipped] Missing ground truth file: {gt_path}")
            continue
        existing.append(cell)
    return existing


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    micro_root = script_dir / "Dataset" / TARGET
    if not micro_root.is_dir():
        raise FileNotFoundError(f"{TARGET} directory not found: {micro_root}")

    valid_cells = existing_cells(TARGET_CELLS, micro_root)
    if not valid_cells:
        raise RuntimeError("No valid cells found to process.")

    output_root = script_dir / OUTPUT_ROOT_NAME
    for cell_name in valid_cells:
        print("\n========================================")
        print(f"[Cell processing started] {cell_name}")
        for pixel_size, denoise, background in product(
            PIXEL_SIZES, DENOISE_VALUES, BACKGROUND_VALUES
        ):
            try:
                print("\n----------------------------------------")
                print(
                    f"[Experiment started] cell={cell_name}, "
                    f"pixel_size={pixel_size}, denoise={denoise}, background={background}"
                )
                run_single_experiment(
                    target=TARGET,
                    cell_name=cell_name,
                    pixel_size=pixel_size,
                    denoise=denoise,
                    background=background,
                    divide=DIVIDE,
                    pad=PAD,
                    pad_size=PAD_SIZE,
                    thres=THRES,
                    output_root=output_root,
                )
            except Exception as exc:  # pragma: no cover - just logging
                print(f"[Error] {cell_name} (pixel={pixel_size}, denoise={denoise}, background={background}): {exc}")
    print("\nAll selected cells processed.")


if __name__ == "__main__":
    main()

