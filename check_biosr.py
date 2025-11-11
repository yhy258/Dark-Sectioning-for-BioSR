import os
import mrcfile
import numpy as np
import matplotlib.pyplot as plt
import tifffile


def extract_header_labels(header):
    label_lines = []
    for i in range(header.label.shape[0]):
        line_bytes = header.label[i]
        line_str = line_bytes.decode('utf-8', errors='ignore').strip()
        if line_str:
            label_lines.append(line_str)
    return "\n".join(label_lines)


def normalize_to_uint16(image):
    img_min = image.min()
    img_max = image.max()
    if (img_max - img_min) > 1e-6:
        normalized = (65535.0 * (image - img_min) / (img_max - img_min)).astype(np.uint16)
    else:
        normalized = np.zeros_like(image, dtype=np.uint16)
    return normalized


def save_ground_truth(image_uint16, output_png, output_tif):
    plt.imshow(image_uint16, vmin=0, vmax=65535)
    plt.colorbar()
    plt.title('SIM Ground Truth')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.savefig(output_png)
    plt.close()

    tifffile.imwrite(output_tif, image_uint16)


def process_cell(cell_dir, cell_name, output_root, gt_name):
    input_path = os.path.join(cell_dir, gt_name)
    if not os.path.exists(input_path):
        print(f"[Skipped] '{cell_name}' not found {gt_name}")
        return

    try:
        with mrcfile.open(input_path, mode='r', permissive=True) as mrc:
            header = mrc.header
            data = mrc.data
            voxel_size = mrc.voxel_size

        print("\n========================================")
        print(f"[Cell processing started] {cell_name}")
        print("\n--- [Header label information] ---")
        full_label_text = extract_header_labels(header)
        if full_label_text:
            print(full_label_text)
        else:
            print("(No saved label)")

        print("\n--- [Pixel size] ---")
        print(f"X: {voxel_size.x:.6f} Å, Y: {voxel_size.y:.6f} Å, Z: {voxel_size.z:.6f} Å")
        print(f"X: {voxel_size.x * 0.1:.6f} nm, Y: {voxel_size.y * 0.1:.6f} nm, Z: {voxel_size.z * 0.1:.6f} nm")

        print(f"Data value range: {data.min()}, {data.max()}")
        print(f"Data shape (Shape): {data.shape}")
        print(f"Data type (Dtype): {data.dtype}")

        if data.ndim == 3:
            image_raw = data[0].astype(np.float64)
        elif data.ndim == 2:
            image_raw = data.astype(np.float64)
        else:
            raise ValueError(f"Unsupported image dimension: {data.ndim}")

        image_uint16 = normalize_to_uint16(image_raw)

        cell_output_dir = os.path.join(output_root, cell_name)
        os.makedirs(cell_output_dir, exist_ok=True)


        output_png = os.path.join(cell_output_dir, 'A_SIM_gt.png')
        output_tif = os.path.splitext(output_png)[0] + '.tif'

        save_ground_truth(image_uint16, output_png, output_tif)
        print(f"[SAVE] {output_png}")

    except Exception as e:
        print(f"[ERROR] {cell_name}: {e}")


if __name__ == "__main__":
    #### We do not need to perform dark sectioning for other subsets (ER, F-actin, CCPs)
    #### since they didn't demonstrate the haze-like artifacts.
    #### If we employ the dark sectioning for other subsets, the quality of the results will be degraded (thickness would be too emphasized).
    target = 'Microtubules'
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if target == 'ER':
        gt_name = 'GTSIM_level_01.mrc'
    else:
        gt_name = 'SIM_gt.mrc'
    micro_root = os.path.join(script_dir, "Dataset", target)
    output_root = os.path.join(script_dir, 'output', target)

    if not os.path.isdir(micro_root):
        raise FileNotFoundError(f"{target} directory not found: {micro_root}")

    os.makedirs(output_root, exist_ok=True)

    cell_entries = sorted(os.listdir(micro_root))
    for cell_entry in cell_entries:
        if target == 'ER':
            cell_dir = os.path.join(micro_root, cell_entry, 'GTSIM')
        else:
            cell_dir = os.path.join(micro_root, cell_entry)
        if not os.path.isdir(cell_dir):
            continue
        process_cell(cell_dir, cell_entry, output_root, gt_name)