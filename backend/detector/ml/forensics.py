import base64
import io
from typing import Any

import numpy as np
from PIL import Image, ImageOps

# Guard against decompression bombs on malformed or malicious images.
Image.MAX_IMAGE_PIXELS = 25_000_000


def normalize_rgb_image(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and safely convert any image mode (RGBA/LA/P/L) to RGB."""
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in ('RGBA', 'LA') or (oriented.mode == 'P' and 'transparency' in oriented.info):
        rgba = oriented.convert('RGBA')
        canvas = Image.new('RGB', rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[3])
        return canvas
    if oriented.mode != 'RGB':
        return oriented.convert('RGB')
    return oriented


def _resave_jpeg_array(rgb_image: Image.Image, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    rgb_image.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    with Image.open(buf) as resaved:
        return np.asarray(resaved.convert('RGB'), dtype=np.int16)


def _encode_heatmap_data_uri(diff_rgb: np.ndarray, scale: int = 12) -> str:
    amplified = np.clip(diff_rgb * scale, 0, 255).astype(np.uint8)
    preview = Image.fromarray(amplified, mode='RGB')
    preview.thumbnail((640, 640))
    buf = io.BytesIO()
    preview.save(buf, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def perform_multi_scale_ela(
    rgb_image: Image.Image,
    primary_quality: int = 90,
    secondary_quality: int = 75,
    scale: int = 12,
    return_tensor_map: bool = False,
) -> dict[str, Any]:
    """
    Compute vectorized Multi-Scale Error Level Analysis (Q=90 and Q=75).

    Comparing both Q90 and Q75 against the input separates uniform high-frequency
    edges from localized compression mismatches characteristic of splicing.
    """
    orig_arr = np.asarray(rgb_image, dtype=np.int16)
    resaved_90 = _resave_jpeg_array(rgb_image, quality=primary_quality)
    resaved_75 = _resave_jpeg_array(rgb_image, quality=secondary_quality)

    diff_90 = np.abs(orig_arr - resaved_90)
    diff_75 = np.abs(orig_arr - resaved_75)

    max_channel_90 = diff_90.max(axis=2)
    max_channel_75 = diff_75.max(axis=2)

    ela_mean = float(max_channel_90.mean())
    ela_std = float(max_channel_90.std())
    ela_p95 = float(np.percentile(max_channel_90, 95))
    high_error_ratio = float((max_channel_90 > 15).mean())

    # Spatial coefficient of variation across a 4x4 grid detects localized tampering.
    h, w = max_channel_90.shape
    grid_means: list[float] = []
    if h >= 16 and w >= 16:
        for row_block in np.array_split(max_channel_90, 4, axis=0):
            for cell in np.array_split(row_block, 4, axis=1):
                grid_means.append(float(cell.mean()))
    spatial_cv = float(np.std(grid_means) / (np.mean(grid_means) + 1e-5)) if grid_means else 0.0

    # Consistency ratio between Q75 and Q90 errors (spliced areas often spike disproportionately at Q90).
    mean_75 = float(max_channel_75.mean())
    scale_ratio = float(ela_mean / (mean_75 + 1e-5))

    ela_score = float(
        np.clip(
            (spatial_cv * 44.0)
            + (high_error_ratio * 210.0)
            + max(0.0, ela_p95 - 12.0) * 1.4
            + max(0.0, scale_ratio - 0.65) * 20.0,
            0.0,
            100.0,
        )
    )

    result: dict[str, Any] = {
        'score': round(ela_score, 2),
        'mean_error': round(ela_mean, 3),
        'std_error': round(ela_std, 3),
        'p95_error': round(ela_p95, 3),
        'high_error_ratio': round(high_error_ratio * 100.0, 2),
        'spatial_cv': round(spatial_cv, 3),
        'scale_ratio': round(scale_ratio, 3),
        'heatmap_data_uri': _encode_heatmap_data_uri(diff_90, scale=scale),
    }

    if return_tensor_map:
        result['ela_array'] = np.clip(diff_90.astype(np.float32) * (scale / 255.0), 0.0, 1.0)

    return result


def compute_block_and_noise_forensics(rgb_image: Image.Image) -> dict[str, Any]:
    """
    Analyze 8x8 JPEG macroblock grid discontinuities, local Laplacian noise variance,
    and RGB cross-channel residual correlation (demosaicing / CFA consistency).
    """
    rgb_arr = np.asarray(rgb_image, dtype=np.float32)
    gray = 0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]
    h, w = gray.shape

    block_score = 0.0
    block_grid_cv = 0.0
    noise_score = 0.0
    noise_cv = 0.0
    cfa_score = 0.0
    suspicious_regions = 0

    if h >= 32 and w >= 32:
        # 1. 8x8 JPEG Block Artifact Grid (global ratio + regional inconsistency)
        dx = np.abs(np.diff(gray, axis=1))
        dy = np.abs(np.diff(gray, axis=0))

        x_boundary = ((np.arange(dx.shape[1]) + 1) % 8) == 0
        y_boundary = ((np.arange(dy.shape[0]) + 1) % 8) == 0

        x_b = float(dx[:, x_boundary].mean()) if x_boundary.any() else 0.0
        x_i = float(dx[:, ~x_boundary].mean()) if (~x_boundary).any() else 0.0
        y_b = float(dy[y_boundary, :].mean()) if y_boundary.any() else 0.0
        y_i = float(dy[~y_boundary, :].mean()) if (~y_boundary).any() else 0.0
        boundary_ratio = ((x_b / (x_i + 1e-4)) + (y_b / (y_i + 1e-4))) / 2.0

        # Quadrant-level block energy dispersion catches spliced patches with shifted/missing JPEG grids.
        quadrant_ratios: list[float] = []
        mid_h, mid_w = h // 2, w // 2
        for y0, y1 in ((0, mid_h), (mid_h, h)):
            for x0, x1 in ((0, mid_w), (mid_w, w)):
                q_dx = dx[y0:y1, x0 : max(x0 + 1, x1 - 1)]
                q_xb = ((np.arange(x0, x0 + q_dx.shape[1]) + 1) % 8) == 0
                if q_xb.any() and (~q_xb).any():
                    quadrant_ratios.append(
                        float(q_dx[:, q_xb].mean() / (q_dx[:, ~q_xb].mean() + 1e-4))
                    )
        block_grid_cv = (
            float(np.std(quadrant_ratios) / (np.mean(quadrant_ratios) + 1e-5))
            if quadrant_ratios
            else 0.0
        )
        block_score = float(
            np.clip(
                max(0.0, boundary_ratio - 1.0) * 110.0 + block_grid_cv * 45.0,
                0.0,
                100.0,
            )
        )

        # 2. Local Laplacian noise variance across 4x4 grid
        laplacian = (
            4.0 * gray[1:-1, 1:-1]
            - gray[:-2, 1:-1]
            - gray[2:, 1:-1]
            - gray[1:-1, :-2]
            - gray[1:-1, 2:]
        )
        patch_vars: list[float] = []
        for row_block in np.array_split(laplacian, 4, axis=0):
            for cell in np.array_split(row_block, 4, axis=1):
                patch_vars.append(float(np.var(cell)))

        if patch_vars:
            median_var = float(np.median(patch_vars))
            std_var = float(np.std(patch_vars))
            noise_cv = std_var / (median_var + 1e-4)
            suspicious_regions = int(sum(1 for v in patch_vars if v > (median_var * 2.5 + 1e-3)))
            noise_score = float(np.clip(noise_cv * 26.0 + suspicious_regions * 6.0, 0.0, 100.0))

        # 3. Cross-channel high-frequency residual correlation (CFA / demosaicing consistency)
        res = (
            4.0 * rgb_arr[1:-1, 1:-1, :]
            - rgb_arr[:-2, 1:-1, :]
            - rgb_arr[2:, 1:-1, :]
            - rgb_arr[1:-1, :-2, :]
            - rgb_arr[1:-1, 2:, :]
        )
        r_flat = res[:, :, 0].ravel()
        g_flat = res[:, :, 1].ravel()
        b_flat = res[:, :, 2].ravel()
        if r_flat.std() > 1e-3 and g_flat.std() > 1e-3 and b_flat.std() > 1e-3:
            rg_corr = float(np.corrcoef(r_flat, g_flat)[0, 1])
            gb_corr = float(np.corrcoef(g_flat, b_flat)[0, 1])
            avg_corr = (rg_corr + gb_corr) / 2.0
            # Natural camera scenes exhibit strong high-frequency inter-channel correlation (~0.75-0.95).
            cfa_score = float(np.clip((0.75 - avg_corr) * 120.0, 0.0, 100.0))

    return {
        'block_score': round(block_score, 2),
        'block_grid_cv': round(block_grid_cv, 3),
        'noise_score': round(noise_score, 2),
        'noise_cv': round(noise_cv, 3),
        'cfa_score': round(cfa_score, 2),
        'suspicious_regions': suspicious_regions,
    }
