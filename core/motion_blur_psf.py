"""Motion blur PSF functions aligned with draw_blur.py.

Per-star line-segment distributed PSF with perpendicular Gaussian decay.
Copied from draw_blur.py for use in core rendering pipeline.
"""

import numpy as np


def generate_blur_gaussian_psf(center_x, center_y, amplitude, blur_sigma, Lxy, sina, cosa, image_size):
    """Generate motion-blurred PSF: line-segment distribution with perpendicular Gaussian decay.

    Motion trail is modeled as a line segment from (start_x, start_y) to (end_x, end_y).
    The PSF is distributed along this line with perpendicular Gaussian decay and endpoint fade-out.

    @param center_x, center_y: star center position (pixel coordinates)
    @param amplitude: peak intensity (gray value)
    @param blur_sigma: Gaussian decay sigma perpendicular to motion direction
    @param Lxy: total motion trail length (pixels)
    @param sina, cosa: sin and cos of motion angle (direction unit vector)
    @param image_size: image dimensions
    @return: (gaussian_patch, (x_min, x_max, y_min, y_max))
    """
    # Normalize direction vector
    direction_len = np.sqrt(sina**2 + cosa**2)
    if direction_len > 0:
        sina = sina / direction_len
        cosa = cosa / direction_len

    # Line segment endpoints relative to center
    half_length = Lxy / 2.0
    start_x = center_x - half_length * cosa
    start_y = center_y - half_length * sina
    end_x = center_x + half_length * cosa
    end_y = center_y + half_length * sina

    # Add margin for perpendicular Gaussian spread
    radius = int(np.ceil(3 * blur_sigma)) + int(np.ceil(blur_sigma * 0.5))

    x_min = max(0, int(np.floor(min(start_x, end_x))) - radius)
    x_max = min(image_size, int(np.ceil(max(start_x, end_x))) + radius + 1)
    y_min = max(0, int(np.floor(min(start_y, end_y))) - radius)
    y_max = min(image_size, int(np.ceil(max(start_y, end_y))) + radius + 1)

    if x_min >= x_max or y_min >= y_max:
        return np.zeros((0, 0), dtype=np.float32), (0, 0, 0, 0)

    # Create coordinate grids
    y_grid = (np.arange(y_min, y_max, dtype=np.float32) + 0.5)[:, np.newaxis]
    x_grid = (np.arange(x_min, x_max, dtype=np.float32) + 0.5)[np.newaxis, :]

    # Line segment parameters
    dx = end_x - start_x
    dy = end_y - start_y
    length_sq = dx * dx + dy * dy

    if length_sq < 1e-6:
        # Degenerate line segment (zero length) - fall back to regular Gaussian
        r_squared = (x_grid - center_x)**2 + (y_grid - center_y)**2
        gaussian = amplitude * np.exp(-r_squared / (2 * blur_sigma**2))
        return gaussian.astype(np.float32, copy=False), (x_min, x_max, y_min, y_max)

    # Project onto line segment
    vx = x_grid - start_x
    vy = y_grid - start_y

    t = (vx * dx + vy * dy) / length_sq

    # Point on line segment closest to grid point
    proj_x = start_x + t * dx
    proj_y = start_y + t * dy

    # Perpendicular distance to line segment
    perp_dist_sq = (x_grid - proj_x)**2 + (y_grid - proj_y)**2

    # Along-track weight (1 everywhere, fades at endpoints)
    along_weight = np.ones_like(t)

    # Distance to segment endpoints
    dist_to_start = np.sqrt((x_grid - start_x)**2 + (y_grid - start_y)**2)
    dist_to_end = np.sqrt((x_grid - end_x)**2 + (y_grid - end_y)**2)
    min_end_dist = np.minimum(dist_to_start, dist_to_end)

    # Determine which points are on segment vs outside (endpoint fade zone)
    segment_mask = (t >= 0) & (t <= 1)
    endpoint_mask = ~segment_mask

    if np.any(endpoint_mask):
        # Endpoint fade using blur_sigma decay rate
        endpoint_weight = np.exp(-min_end_dist[endpoint_mask]**2 / (2 * blur_sigma**2))
        along_weight[endpoint_mask] = endpoint_weight

    # Perpendicular Gaussian decay
    perp_gaussian = np.exp(-perp_dist_sq / (2 * blur_sigma**2))

    # Combined: amplitude * 0.5 * perpendicular_decay * along_track_weight
    gaussian = (amplitude * 0.5) * perp_gaussian * along_weight

    return gaussian.astype(np.float32, copy=False), (x_min, x_max, y_min, y_max)


def generate_gaussian_psf(center_x, center_y, amplitude, sigma, image_size):
    """Generate standard 2D Gaussian PSF.

    @param center_x, center_y: star center (pixel coordinates)
    @param amplitude: peak intensity
    @param sigma: Gaussian spread radius (pixels)
    @param image_size: image dimensions
    @return: (gaussian_patch, (x_min, x_max, y_min, y_max))
    """
    radius = int(np.ceil(3 * sigma))
    x_min = max(0, int(center_x) - radius)
    x_max = min(image_size, int(center_x) + radius + 1)
    y_min = max(0, int(center_y) - radius)
    y_max = min(image_size, int(center_y) + radius + 1)

    if x_min >= x_max or y_min >= y_max:
        return np.zeros((0, 0), dtype=np.float32), (0, 0, 0, 0)

    y_coords = (np.arange(y_min, y_max, dtype=np.float32) + 0.5)[:, np.newaxis]
    x_coords = (np.arange(x_min, x_max, dtype=np.float32) + 0.5)[np.newaxis, :]

    r_squared = (x_coords - center_x)**2 + (y_coords - center_y)**2
    gaussian = amplitude * np.exp(-r_squared / (2 * sigma**2))

    return gaussian.astype(np.float32, copy=False), (x_min, x_max, y_min, y_max)
