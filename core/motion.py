"""Shutter integration for a camera rotating about its body axes."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .star_catalog import (ProjectedStars, camera_basis, focal_pixels,
                           project_camera_vectors, sky_vectors)


def motion_active(omega, exposure):
    if not np.isfinite(exposure) or exposure < 0 or not np.all(np.isfinite(omega)):
        raise ValueError('exposure must be finite and non-negative, and angular rates must be finite')
    return exposure > 0 and np.any(omega)


def exposure_catalog(catalog, sensor, pose, omega, exposure, psf):
    """Keep all stars capable of reaching the sensor during the shutter."""
    if not motion_active(omega, exposure):
        return ProjectedStars.from_catalog(catalog, sensor, *pose)

    ra, dec = np.asarray(catalog[:, :2], dtype=float).T
    vectors = sky_vectors(ra, dec)
    basis = camera_basis(*pose)
    focal = focal_pixels(sensor.fov_deg, sensor.image_size)
    reach = sensor.image_size / 2 + math.ceil(3 * psf.sigma) + 1
    half_angle = math.atan(math.sqrt(2) * reach / focal)
    swept_angle = min(math.pi, half_angle + np.linalg.norm(omega) * exposure)
    indices = np.flatnonzero(vectors @ basis[2] >= math.cos(swept_angle))
    vectors = vectors[indices]
    xy = project_camera_vectors(vectors @ basis.T, sensor.fov_deg, sensor.image_size)
    return ProjectedStars(xy, np.asarray(catalog[indices, 2], dtype=float), catalog[indices, 3],
                          np.ones(len(indices), dtype=bool), indices, vectors)


def integrate_exposure(stars, sensor, psf, pose, omega, exposure, amplitudes, max_dt=None):
    """Return the expected image and per-source flux-weighted centroids."""
    size = sensor.image_size
    image = np.zeros((size, size), dtype=np.float32)
    focal = focal_pixels(sensor.fov_deg, size)
    radius = math.ceil(3 * psf.sigma) + 1
    if stars.inertial_vectors is None:
        directions = np.column_stack(((stars.pixel_coords - size / 2) / focal, np.ones(len(stars.vmag))))
    else:
        directions = stars.inertial_vectors @ camera_basis(*pose).T

    # Bound the angular-to-pixel speed across the PSF support at the image corners.
    max_slope = math.sqrt(2) * (size / 2 + radius) / focal
    max_displacement = np.linalg.norm(omega) * exposure * focal * (1 + max_slope**2)
    count = max(2, math.ceil(max_displacement / 0.5))
    if max_dt is not None:
        if not math.isfinite(max_dt) or max_dt <= 0:
            raise ValueError('sub_frame_dt_s must be finite and positive')
        count = max(count, math.ceil(exposure / max_dt))
    sample_times = (np.arange(count) + 0.5) * exposure / count
    rotations = Rotation.from_rotvec(-np.asarray(omega) * sample_times[:, None]).as_matrix()
    sub_amplitudes = amplitudes / count
    totals = np.zeros(len(amplitudes))
    moments = np.zeros((len(amplitudes), 2))
    pixel_indices = np.arange(size)
    for rotation in rotations:
        xy = project_camera_vectors(directions @ rotation.T, sensor.fov_deg, size)
        near = np.flatnonzero(np.all((xy >= -radius) & (xy < size + radius), axis=1))
        for i in near:
            x, y = xy[i]
            patch, (x0, x1, y0, y1) = psf.generate(x + 0.5, y + 0.5, sub_amplitudes[i], size)
            if patch.size:
                image[y0:y1, x0:x1] += patch
                columns = patch.sum(axis=0, dtype=float)
                totals[i] += columns.sum()
                moments[i, 0] += columns @ pixel_indices[x0:x1]
                moments[i, 1] += patch.sum(axis=1, dtype=float) @ pixel_indices[y0:y1]

    visible = totals > 0
    endpoints = []
    for t in (0.0, exposure / 2, exposure):
        rotation = Rotation.from_rotvec(-np.asarray(omega) * t).as_matrix()
        endpoints.append(project_camera_vectors(directions[visible] @ rotation.T, sensor.fov_deg, size))
    coords = moments[visible] / totals[visible, None]
    return image, visible, coords, {
        'star_position_reference': 'exposure_centroid',
        'star_trails': np.stack(endpoints, axis=1),
        'sub_exposures': count,
    }
