"""Write float32 science images with a TAN WCS at shutter opening.

Physics data stores bias-subtracted electrons. Simple data stores ADU.
"""
from __future__ import annotations
import numpy as np

try:
    from astropy.io import fits
except ImportError:                     # astropy 缺失时静默降级
    fits = None


def _plate_scale(fov_deg: float, size: int) -> float:
    return float(np.rad2deg(np.tan(np.deg2rad(fov_deg / 2))) / (size / 2))


def _cd_matrix(fov_deg: float, size: int, roll_deg: float) -> np.ndarray:
    """像素偏移通过渲染器 roll 的逆旋转转换为切平面坐标。"""
    scale = _plate_scale(fov_deg, size)
    r = np.deg2rad(roll_deg)
    c, s = np.cos(r), np.sin(r)
    return scale * np.array([[c, s], [-s, c]])


def write_fits(path, electrons: np.ndarray, meta: dict) -> bool:
    """写 FITS。返回 False 表示 astropy 不可用。"""
    if fits is None:
        return False
    h = fits.Header()
    sensor = meta.get("sensor", {})
    pose = meta.get("camera_pose", {})
    size = int(sensor.get("image_size", electrons.shape[0]))
    fov = float(sensor.get("fov_deg", 0.0))
    roll = float(pose.get("roll_deg", 0.0))

    h["SIMPLE"] = True
    h["BITPIX"] = -32
    h["NAXIS"] = 2
    h["NAXIS1"] = electrons.shape[1]
    h["NAXIS2"] = electrons.shape[0]
    h["EXTEND"] = True

    # --- 仪器与观测 ---
    h["INSTRUME"] = ("StarSim", "simulated star tracker")
    h["TELESCOP"] = ("StarSim-pinhole", "ideal pinhole, no distortion")
    h["OBSERVER"] = ("synthetic", "")
    h["DATE-OBS"] = (pose.get("time") or "2000-01-01T00:00:00", "UTC")
    h["EXPTIME"] = (float(pose.get("exposure_time_s", 0.0)), "s")
    h["SIMULAT"] = (True, "synthetic frame")

    simple = meta.get('imaging_model') == 'simple'
    bit_depth = int(sensor.get("bit_depth", 8 if simple else 16))
    h["BUNIT"] = "adu" if simple else "electron"
    h["BITDEPTH"] = (bit_depth, "bit")
    if not simple:
        full_well = float(sensor.get("fwc_electrons", 0.0))
        gain = float(sensor.get("gain_e_per_adu", 0.0)) or full_well / (2 ** bit_depth - 1)
        h["GAIN"] = (gain, "e-/ADU")
        h["RON"] = (float(sensor.get("read_noise_electrons", 0.0)), "e- read noise")
        h["BIAS"] = (float(sensor.get("bias_adu", 0.0)), "ADU, add back to recover raw")
        h["FULLWELL"] = (full_well, "e-")
        h["DARK"] = (float(sensor.get("dark_current_eps", 0.0)), "e-/pix/s")
        h["SHOTNOIS"] = (bool(sensor.get("shot_noise", True)), "Sample Poisson electron counts")
        h["ADCDITH"] = (bool(sensor.get("adc_dither", True)), "Dither before ADC quantization")
        h["QE"] = (float(sensor.get("quantum_efficiency", 0.0)), "")
        h["OPTTRAN"] = (float(sensor.get("optical_efficiency", 0.0)), "")
        h["APTRAD"] = (float(sensor.get("aperture_radius_mm", 0.0)), "mm")
        h["BANDW"] = (float(sensor.get("v_bandwidth_um", 0.0)), "um")

    # --- 光学与像元 ---
    scale = _plate_scale(fov, size) if fov and size else 0.0
    if sensor.get('zeropoint_mag') is not None:
        h['ZEROPNT'] = (float(sensor['zeropoint_mag']), 'mag for one detected electron per second')
    h["PIXSCALE"] = (scale * 3600.0, "arcsec/pix")
    h["FOVDEG"] = (fov, "deg")
    if 'sigma_psf' in sensor:
        h["FWHMPX"] = (float(sensor["sigma_psf"]) * 2.3548, "pix")
        h["PSFSIG"] = (float(sensor["sigma_psf"]), "pix, Gaussian sigma")

    # --- 指向 ---
    h["RA"] = (float(pose.get("ra_deg", 0.0)), "deg, boresight")
    h["DEC"] = (float(pose.get("dec_deg", 0.0)), "deg, boresight")
    h["ROLL"] = (roll, "deg")
    h['WCSREF'] = ('START', 'Reference attitude at exposure start')
    for k in ("wx_rad_s", "wy_rad_s", "wz_rad_s"):
        h[k.upper()] = (float(pose.get(k, 0.0)), "rad/s")

    # --- 星表 ---
    h["CATALOG"] = (str(meta.get("catalog_path", "")), "source catalogue")
    h["NSTARS"] = (int(meta.get("star_count", 0)), "stars in FOV")

    # --- WCS (TAN, 无畸变) ---
    if scale:
        cd = _cd_matrix(fov, size, roll)
        h["WCSAXES"] = 2
        h["CTYPE1"] = "RA---TAN"
        h["CTYPE2"] = "DEC--TAN"
        h["CUNIT1"] = "deg"
        h["CUNIT2"] = "deg"
        h["RADESYS"] = "ICRS"
        h["CRVAL1"] = float(pose.get("ra_deg", 0.0))
        h["CRVAL2"] = float(pose.get("dec_deg", 0.0))
        h["CRPIX1"] = size / 2.0 + 1.0
        h["CRPIX2"] = size / 2.0 + 1.0
        h["CD1_1"] = float(cd[0, 0]); h["CD1_2"] = float(cd[0, 1])
        h["CD2_1"] = float(cd[1, 0]); h["CD2_2"] = float(cd[1, 1])

    fits.PrimaryHDU(data=electrons.astype(np.float32, copy=False), header=h).writeto(
        path, overwrite=True, output_verify="fix")
    return True


def to_preview(electrons: np.ndarray, stretch: float | None = None,
               percentile: float = 99.9) -> np.ndarray:
    """电子数 -> 可看的 uint8（asinh 拉伸）。"""
    a = np.clip(np.asarray(electrons, dtype=float), 0, None)
    if stretch is None:
        hi = np.percentile(a, percentile)
        stretch = max(hi / 20.0, 1e-6)
    out = np.arcsinh(a / stretch)
    denom = np.arcsinh(max(np.percentile(a, percentile), 1e-6) / stretch) or 1.0
    return (np.clip(out / denom, 0, 1) * 255).astype(np.uint8)


def adu_preview(counts, bias, gain):
    """Use the ADC histogram and a small lookup table for the asinh preview."""
    n_levels = np.iinfo(counts.dtype).max + 1
    histogram = np.zeros(n_levels, dtype=np.int64)
    for start in range(0, len(counts), 512):
        histogram += np.bincount(counts[start:start + 512].ravel(), minlength=n_levels)
    cumulative = np.cumsum(histogram)
    rank = (counts.size - 1) * 0.999
    low, high = np.searchsorted(cumulative, (int(np.floor(rank)), int(np.ceil(rank))), side='right')
    levels = np.maximum((np.arange(cumulative.size, dtype=np.float32) - bias) * gain, 0).astype(float)
    reference = max(levels[low] + (levels[high] - levels[low]) * (rank % 1), 1e-6)
    stretch = max(reference / 20.0, 1e-6)
    lookup = np.arcsinh(levels / stretch) / np.arcsinh(reference / stretch)
    return (np.clip(lookup, 0, 1) * 255).astype(np.uint8)[counts]
