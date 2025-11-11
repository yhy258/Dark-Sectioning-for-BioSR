import os
import mrcfile
import numpy as np
import matplotlib.pyplot as plt


def get_data(path):
    try:
        with mrcfile.open(path, mode='r', permissive=True) as mrc:
            header = mrc.header
            data = mrc.data
            assert len(data.shape) == 2, "Data should be 2D image"

        return data

    except Exception as e:
        print(f"Error: {e}")
        return None


import tifffile
import numpy as np
import os
import math
from scipy.ndimage import gaussian_filter, minimum_filter, uniform_filter
from scipy.special import j1

# --- 1. 'helpfunctions'의 Python 변환 ---

def PSF_Generator_py(lambada, pixelsize, NA, w, factor):
    """
    (Actually, it generates OTF (Optical Transfer Function))
    """
    w = int(w)
    # 1. Create R coordinate system (Consider FFT periodicity (wrap-around))
    x = np.linspace(0, w - 1, w)
    y = np.linspace(0, w - 1, w)
    X, Y = np.meshgrid(x, y)
    
    Rx = np.minimum(X, np.abs(X - w))
    Ry = np.minimum(Y, np.abs(Y - w))
    R = np.sqrt(Rx**2 + Ry**2)

    # 2. Define scale and epsilon (eps)
    scale = 2 * np.pi * NA / lambada * pixelsize
    scale = scale * factor
    eps = np.finfo(float).eps # MATLAB's eps
    
    # 3. Calculate OTF (Fourier transform of Airy disk)
    # Use J1 Bessel function
    OTF = (2 * j1(scale * R + eps) / (scale * R + eps))**2
    
    # 4. Normalize and fftshift
    OTF = OTF / np.sum(OTF)
    OTF = np.fft.fftshift(OTF)
    return OTF

def lpgauss_py(H, W, sigma):
    """
    Convert MATLAB's lpgauss function.
    (0,0) frequency component is shifted to [0,0] index.
    Gaussian low-pass filter is generated.
    """
    H, W = float(H), float(W)
    kcx = float(sigma)
    kcy = (H / W) * kcx
    
    x_range = np.arange(-np.floor(W / 2), np.floor((W - 1) / 2) + 1)
    y_range = np.arange(-np.floor(H / 2), np.floor((H - 1) / 2) + 1)
    x, y = np.meshgrid(x_range, y_range)
    
    temp = -(x**2 / (kcx**2) + y**2 / (kcy**2))
    out = np.exp(temp)
    
    # Same as MATLAB's ifftshift(exp(temp))
    return np.fft.ifftshift(out)

def hpgauss_py(H, W, sigma):
    """ Convert MATLAB's hpgauss function. """
    return 1.0 - lpgauss_py(H, W, sigma)

def separateHiLo_py(image, params, deg, divide):
    """
    Convert MATLAB's separateHiLo function.
    Perform frequency space filtering.
    """
    Nx, Ny = params['Nx'], params['Ny']
    NA = params['NA']
    emwavelength = params['emwavelength']
    pixel_size = params['pixelsize']
    
    res = 0.5 * emwavelength / NA / params.get('factor', 1.0)
    k_m = Ny / (res / pixel_size)
    kc = np.floor(k_m * 0.2)
    sigmaLP = kc * 2 / 2.355

    # Generate filters
    lp = lpgauss_py(Nx, Ny, sigmaLP * 2 * divide)
    hp = hpgauss_py(Nx, Ny, sigmaLP * 2 * divide)
    elp = lpgauss_py(Nx, Ny, sigmaLP / deg)
    
    # FFT (Implement second block of MATLAB (use fftshift))
    F_image = np.fft.fftshift(np.fft.fft2(image))
    
    # Apply fftshift to filters
    lp_shifted = np.fft.fftshift(lp)
    hp_shifted = np.fft.fftshift(hp)
    elp_shifted = np.fft.fftshift(elp)

    # Apply filters
    Hi = np.real(np.fft.ifft2(np.fft.ifftshift(F_image * hp_shifted)))
    Lo = np.real(np.fft.ifft2(np.fft.ifftshift(F_image * lp_shifted)))
    EL = np.real(np.fft.ifft2(np.fft.ifftshift(F_image * elp_shifted)))
    
    return Hi, Lo, lp, EL

def confirm_block_py(params, lp_filter):
    """
    Convert MATLAB's confirm_block function. (Modified version)
    """
    Nx, Ny = params['Nx'], params['Ny']
    
    # 1. Generate PSF in spatial domain (shifted center)
    PSF_spatial_shifted = PSF_Generator_py(
        params['emwavelength'],
        params['pixelsize'],
        params['NA'],
        params['Nx'], # w=Nx
        params['factor']
    )
    
    # 2. Convert PSF to frequency domain (MATLAB's fft2(PSF))
    #    Shift PSF to origin with ifftshift and perform fft -> fftshift
    #    (PSF_spatial_shifted가 이미 fftshift된 상태이므로)
    F_PSF = np.fft.fft2(np.fft.ifftshift(PSF_spatial_shifted))
    F_PSF_shifted = np.fft.fftshift(F_PSF)

    # 3. Shift low-pass filter to center in frequency domain (MATLAB's fftshift(lp))
    lp_filter_shifted = np.fft.fftshift(lp_filter)
    
    # 4. Multiply in frequency domain
    PSF_Lo_OTF = F_PSF_shifted * lp_filter_shifted
    
    # 5. Convert back to spatial domain
    PSF_Lo = np.abs(np.fft.ifft2(np.fft.ifftshift(PSF_Lo_OTF)))
    PSF_Lo = PSF_Lo / PSF_Lo.max()
    
    # 6. Find radius from center to 1% threshold
    center_x = Nx // 2
    
    radius = 0
    for count_x in range(center_x, Nx):
        if PSF_Lo[count_x, center_x] < 0.01:
            radius = count_x - center_x
            break
    else:
        radius = Nx // 4 # If threshold is not found

    # Block size must be odd (minimum 3)
    block_size = max(3, radius * 2 + 1)
    
    return block_size

def get_dark_channel_py(image, win_size):
    """
    Convert MATLAB's get_dark_channel(parfor version) to
    Replace with Scipy's high-performance minimum_filter.
    """
    # MATLAB code pads with Inf.
    # mode='constant' and cval=np.inf have the same effect.
    return minimum_filter(image, size=win_size, mode='constant', cval=np.inf)

def get_atmosphere_py(img, dark_channel, num_brightest_pct=0.001):
    """ 
    Standard implementation of 'get_atmosphere' (missing).
    Average of original image pixels corresponding to top 0.1% pixels of dark channel.
    """
    num_pixels = img.size
    num_brightest = int(max(1, num_pixels * num_brightest_pct))
    
    flat_dark = dark_channel.flatten()
    flat_img = img.flatten()
    
    indices = np.argsort(flat_dark)[-num_brightest:]
    
    return np.mean(flat_img[indices])

def get_transmission_estimate_py(A, img, omega, win_size):
    """ Standard implementation of 'get_transmission_estimate' (missing). """
    normalized_img = img / (A + 1e-6)
    dark_channel = get_dark_channel_py(normalized_img, win_size)
    transmission = 1.0 - omega * dark_channel
    return np.clip(transmission, 0.1, 1.0)

def get_radiance_py(A, img, transmission):
    """ Standard implementation of 'get_radiance' (Haze-free formula) (missing). """
    radiance = (img - A) / (transmission + 1e-6) + A
    return radiance

def window_sum_filter_py(image, radius):
    """
    Python implementation of 'window_sum_filter' (missing).
    Use Scipy's uniform_filter (average) to calculate sum.
    """
    # MATLAB's radius usually means window_size = 2*r + 1
    window_size = 2 * radius + 1
    # Use 'symmetric' mode (similar to MATLAB 'replicate')
    mean_filtered = uniform_filter(image, size=window_size, mode='mirror')
    # Average -> Sum
    return mean_filtered * (window_size * window_size)

def guided_filter_py(guide, target, radius, eps):
    """ Convert MATLAB's guided_filter function. """
    h, w = guide.shape
    
    avg_denom = window_sum_filter_py(np.ones((h, w)), radius)
    
    mean_g = window_sum_filter_py(guide, radius) / avg_denom
    mean_t = window_sum_filter_py(target, radius) / avg_denom
    
    corr_gg = window_sum_filter_py(guide * guide, radius) / avg_denom
    corr_gt = window_sum_filter_py(guide * target, radius) / avg_denom
    
    var_g = corr_gg - mean_g * mean_g
    cov_gt = corr_gt - mean_g * mean_t
    
    a = cov_gt / (var_g + eps)
    b = mean_t - a * mean_g
    
    mean_a = window_sum_filter_py(a, radius) / avg_denom
    mean_b = window_sum_filter_py(b, radius) / avg_denom
    
    q = mean_a * guide + mean_b
    return q

def dehaze_fast2_py(image, omega, win_size, EL, dep, thres):
    """
    Implement MATLAB's dehaze_fast2 main logic in Python.
    (Include missing sub-functions)
    """
    
    # 1. Calculate minimum/maximum atmosphere (based on mask)
    mask = (image < thres)
    
    dark_channel_masked = get_dark_channel_py(image * mask, win_size)
    min_atmosphere = get_atmosphere_py(image * mask, dark_channel_masked)
    
    dark_channel_full = get_dark_channel_py(image, win_size)
    max_atmosphere = get_atmosphere_py(image, dark_channel_full)
    
    # 2. Create final atmosphere map using EL
    if (EL.max() - EL.min()) > 1e-6:
        EL_norm = (EL - EL.min()) / (EL.max() - EL.min())
    else:
        EL_norm = np.zeros_like(EL)
    
    A = EL_norm * (max_atmosphere - min_atmosphere) + min_atmosphere
    A = dep * A # Apply 'dep' parameter
    
    # 3. Estimate transmission (Transmission)
    trans_est = get_transmission_estimate_py(A, image, omega, win_size)
    
    # 4. Refine transmission map (Guided Filter)
    r = 15      # Fixed value in MATLAB code
    res = 0.001 # Fixed value in MATLAB code
    transmission = guided_filter_py(image, trans_est, r, res)
    
    # 5. Restore final image (Radiance)
    radiance = get_radiance_py(A, image, transmission)
    
    return np.clip(radiance, 0, 255)


# --- 2. Run main script ---
if __name__ == "__main__":
    #### We do not need to perform dark sectioning for other subsets (ER, F-actin, CCPs)
    #### since they didn't demonstrate the haze-like artifacts.
    #### If we employ the dark sectioning for other subsets, the quality of the results will be degraded (thickness would be too emphasized).
    print("Dark Sectioning (Python 2D) started...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    target = 'Microtubules'
    if target == 'ER':
        gt_name = 'GTSIM_level_01.mrc'
        micro_root = os.path.join(script_dir, "Dataset", target)
        output_root = os.path.join(script_dir, 'output', target)
    else:
        gt_name = 'SIM_gt.mrc'
        micro_root = os.path.join(script_dir, "Dataset", target)
        output_root = os.path.join(script_dir, 'output', target)
    output_file = 'Dark_output_2D.png'

    if not os.path.isdir(micro_root):
        raise FileNotFoundError(f"{target} directory not found: {micro_root}")

    os.makedirs(output_root, exist_ok=True)

    ## See the every results, since we don't know the magnification of the original image.
    pixel_sizes = [1000, 3000, 5000, 7000, 10000, 20000]
    denoise_values = [0, 1]
    background_values = [0, 1]
    #### Default values.
    thres = 60
    divide = 0.5
    pad = 1
    pad_size = 15

    cell_entries = sorted(os.listdir(micro_root))

    for cell_entry in cell_entries:
        if target == 'ER':
            cell_dir = os.path.join(micro_root, cell_entry, 'GTSIM')
        else:
            cell_dir = os.path.join(micro_root, cell_entry)
        if not os.path.isdir(cell_dir):
            continue

        input_path = os.path.join(cell_dir, gt_name)
        if not os.path.exists(input_path):
            print(f"[Skipped] '{cell_entry}' not found {gt_name}")
            continue

        print("\n========================================")
        print(f"[Cell processing started] {cell_entry}")
        cell_output_dir = os.path.join(output_root, cell_entry)
        os.makedirs(cell_output_dir, exist_ok=True)

        try:
            image_stack = get_data(input_path)
            if image_stack.ndim == 3:
                print(f"3D stack detected. Processing first slice (0) as 2D image.")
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
                image_square = np.pad(image_norm, ((0, pad_diff), (0, 0)), mode='constant', constant_values=0)
            elif Ny0 < Nx0:
                pad_diff = Nx0 - Ny0
                image_square = np.pad(image_norm, ((0, 0), (0, pad_diff)), mode='constant', constant_values=0)
            else:
                image_square = image_norm

            Nx, Ny = image_square.shape
            print(f"Square padding size: (Nx={Nx}, Ny={Ny})")

            base_pad_h = int(np.floor(Nx / pad_size)) + 1
            base_pad_w = int(np.floor(Ny / pad_size)) + 1
            base_pad_width = ((base_pad_h, base_pad_h), (base_pad_w, base_pad_w))
            base_pad_mode = 'symmetric' if pad == 1 else 'constant'

            for pixel_size in pixel_sizes:
                for denoise in denoise_values:
                    for background in background_values:
                        print("\n----------------------------------------")
                        print(f"[Experiment started] pixel_size={pixel_size}, denoise={denoise}, background={background}")

                        config_dir_name = f"pixelsize_{pixel_size}_background_{background}_denoise_{denoise}"
                        config_dir = os.path.join(cell_output_dir, config_dir_name)
                        os.makedirs(config_dir, exist_ok=True)
                        output_path_png = os.path.join(config_dir, output_file)
                        output_path_tif = os.path.splitext(output_path_png)[0] + '.tif'

                        params = {
                            'Nx': Nx,
                            'Ny': Ny,
                            'NA': 1.7,
                            'emwavelength': 488,
                            'pixelsize': pixel_size,
                            'factor': 2
                        }

                        if background == 1:
                            maxtime = 2
                            deg_matrix = [6, 3, 1.2]
                            dep_matrix = [3, 3, 2]
                            hl_matrix = [1, 1, 1]
                        else:
                            maxtime = 1
                            deg_matrix = [6]
                            dep_matrix = [3]
                            hl_matrix = [1]

                        image_iter = image_square.copy()
                        pad_width = base_pad_width
                        pad_mode = base_pad_mode

                        for time in range(maxtime):
                            print(f"  --- Iteration {time + 1} / {maxtime} ---")

                            if pad_mode == 'symmetric':
                                image_padded = np.pad(image_iter, pad_width, mode='symmetric')
                            else:
                                image_padded = np.pad(image_iter, pad_width, mode='constant', constant_values=0)

                            params['Nx'], params['Ny'] = image_padded.shape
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
                            params['Nx'], params['Ny'] = Nx, Ny

                        result_final = image_iter

                        if denoise == 1:
                            print("    Applying Gaussian noise removal...")
                            result_final = gaussian_filter(result_final, sigma=1)

                        if Nx != Nx0 or Ny != Ny0:
                            result_final = result_final[:Nx0, :Ny0]
                            print(f"    Cropped to original size (Nx0={Nx0}, Ny0={Ny0}).")

                        final_max = result_final.max()
                        final_min = result_final.min()
                        if (final_max - final_min) > 1e-6:
                            final_image = (65535.0 * (result_final - final_min) / (final_max - final_min)).astype(np.uint16)
                        else:
                            final_image = np.zeros_like(result_final, dtype=np.uint16)

                        plt.imshow(final_image)
                        plt.colorbar()
                        plt.title('Dark Sectioning Result')
                        plt.xlabel('X')
                        plt.ylabel('Y')
                        plt.savefig(output_path_png)
                        plt.close()

                        tifffile.imwrite(output_path_tif, final_image)
                        print(f"[Experiment completed] {output_path_png}")

        except Exception as e:
            print(f"[Error] {cell_entry}: {e}")