"""Star catalog loaders."""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class StarCatalog(ABC):
    """Abstract base class for star catalogs."""

    @abstractmethod
    def load(self) -> np.ndarray:
        """Load catalog stars.

        Returns:
            ndarray of shape (N, 4) with columns [ra_deg, dec_deg, vmag, hr_id]
            RA/Dec in degrees, Vmag is visual magnitude, HR is Harvard Revised number
        """
        pass

    def to_unit_sphere(self, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        """Convert RA/Dec (degrees) to unit sphere coordinates (x, y, z)."""
        ra_rad = np.deg2rad(ra_deg)
        dec_rad = np.deg2rad(dec_deg)
        x = np.cos(dec_rad) * np.cos(ra_rad)
        y = np.cos(dec_rad) * np.sin(ra_rad)
        z = np.sin(dec_rad)
        return np.stack([x, y, z], axis=1)

    def to_ra_dec(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple:
        """Convert unit sphere coords back to RA/Dec in degrees."""
        dec_rad = np.arcsin(np.clip(z, -1.0, 1.0))
        ra_rad = np.arctan2(y, x)
        # Wrap RA to [0, 2π]
        ra_rad = ra_rad % (2 * np.pi)
        return np.rad2deg(ra_rad), np.rad2deg(dec_rad)


class SAOCatalog(StarCatalog):
    """Loads SAO star catalog from CSV.

    Expected columns: HR, J2000_RA, J2000_Dec, Vmag, code, x, y, z
    The x, y, z columns are already unit-sphere coordinates.
    """

    def __init__(self, path: str):
        self.path = path

    def load(self) -> np.ndarray:
        df = pd.read_csv(self.path)
        # x, y, z are unit sphere coords already
        # Convert back to RA/Dec for consistency
        x = df['x'].values
        y = df['y'].values
        z = df['z'].values
        ra_deg, dec_deg = self.to_ra_dec(x, y, z)
        vmag = df['Vmag'].values
        hr_id = df['HR'].values
        return np.stack([ra_deg, dec_deg, vmag, hr_id], axis=1)


class RandomCatalog(StarCatalog):
    """Generates random stars on the celestial sphere for testing."""

    def __init__(self, n_stars: int = 500, vmag_min: float = -1.0, vmag_max: float = 8.0,
                 seed: int = None):
        self.n_stars = n_stars
        self.vmag_min = vmag_min
        self.vmag_max = vmag_max
        self.rng = np.random.default_rng(seed)

    def load(self) -> np.ndarray:
        # Uniform distribution on sphere via two angles
        ra_deg = self.rng.uniform(0, 360, self.n_stars)
        sin_dec = self.rng.uniform(-1, 1, self.n_stars)
        dec_rad = np.arcsin(sin_dec)
        dec_deg = np.rad2deg(dec_rad)
        vmag = self.rng.uniform(self.vmag_min, self.vmag_max, self.n_stars)
        hr_id = np.arange(self.n_stars)
        return np.stack([ra_deg, dec_deg, vmag, hr_id], axis=1)


def project_stars_gnomonic(stars, fov, image_size, ra_0, dec_0, roll_deg=0.0):
    """Gnomonic (tangent) projection of stars onto image plane.

    This is the proper astronomy projection used in star_proj.py.

    Parameters:
        stars: shape (n, 2), each row [ra_deg, dec_deg] in degrees
        fov: field of view in degrees
        image_size: image width/height in pixels (assumes square)
        ra_0, dec_0: optical axis center in degrees
        roll_deg: rotation about optical axis in degrees (positive = CCW)

    Returns:
        visible_stars: shape (m, 3), each row [index, u, v] pixel coords
    """
    # Convert to radians
    ra = np.deg2rad(stars[:, 0])
    dec = np.deg2rad(stars[:, 1])
    ra_0_rad = np.deg2rad(ra_0)
    dec_0_rad = np.deg2rad(dec_0)
    fov_rad = np.deg2rad(fov)

    # 1. Star unit vectors
    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)

    # 2. Optical axis unit vector
    x0 = np.cos(dec_0_rad) * np.cos(ra_0_rad)
    y0 = np.cos(dec_0_rad) * np.sin(ra_0_rad)
    z0 = np.sin(dec_0_rad)

    # 3. Build tangent plane orthonormal basis vectors
    if np.allclose(dec_0_rad, np.pi/2) or np.allclose(dec_0_rad, -np.pi/2):
        e1 = np.array([1.0, 0, 0])
    else:
        e1 = np.array([-y0, x0, 0])
    e1 /= np.linalg.norm(e1)

    e2 = np.cross([x0, y0, z0], e1)
    e2 /= np.linalg.norm(e2)

    # 4. Visibility check
    dot_product = x * x0 + y * y0 + z * z0
    mask_visible = dot_product > 0

    # 5. Project onto tangent plane
    theta_x = (x[mask_visible] * e1[0] + y[mask_visible] * e1[1] +
               z[mask_visible] * e1[2]) / dot_product[mask_visible]
    theta_y = (x[mask_visible] * e2[0] + y[mask_visible] * e2[1] +
               z[mask_visible] * e2[2]) / dot_product[mask_visible]

    # 6. Convert to pixel coordinates
    pixel_scale = np.tan(fov_rad / 2) / (image_size / 2)
    u = theta_x / pixel_scale
    v = theta_y / pixel_scale

    # Apply roll rotation (rotation about optical axis)
    if roll_deg != 0.0:
        roll_rad = np.deg2rad(roll_deg)
        cos_r = np.cos(roll_rad)
        sin_r = np.sin(roll_rad)
        u_rot = u * cos_r - v * sin_r
        v_rot = u * sin_r + v * cos_r
        u, v = u_rot, v_rot

    # Center in image
    u = image_size / 2 + u
    v = image_size / 2 + v

    # 7. Filter to image bounds
    indices = np.where(mask_visible)[0]
    valid_mask = (u >= 0) & (u < image_size) & (v >= 0) & (v < image_size)
    final_indices = indices[valid_mask]
    final_u = u[valid_mask]
    final_v = v[valid_mask]

    return np.column_stack([final_indices, final_u, final_v])


class ProjectedStars:
    """Stars projected onto the image plane.

    Attributes:
        pixel_coords: ndarray of shape (N, 2) with (x, y) in pixels
        vmag: ndarray of shape (N,) with visual magnitudes
        hr_id: ndarray of shape (N,) with HR catalog IDs
        valid: boolean mask indicating which stars project inside the image
        indices: original indices into the catalog array
        inertial_vectors: ndarray of shape (N, 3) with unit sphere coords (x, y, z) in ICRF
    """

    def __init__(self, pixel_coords: np.ndarray, vmag: np.ndarray, hr_id: np.ndarray,
                 valid: np.ndarray, indices: np.ndarray,
                 inertial_vectors: np.ndarray = None):
        self.pixel_coords = pixel_coords
        self.vmag = vmag
        self.hr_id = hr_id
        self.valid = valid
        self.indices = indices
        self.inertial_vectors = inertial_vectors  # shape (N, 3), unit sphere coords in ICRF

    @classmethod
    def from_catalog(cls, catalog_stars: np.ndarray, sensor, ra_0: float = 0.0,
                     dec_0: float = 0.0, roll_deg: float = 0.0) -> 'ProjectedStars':
        """Project catalog stars onto sensor image plane using gnomonic projection.

        Args:
            catalog_stars: (N, 4) array [ra_deg, dec_deg, vmag, hr_id]
            sensor: SensorParams instance
            ra_0, dec_0: optical axis center in degrees (default 0, 0)
            roll_deg: rotation about optical axis in degrees (default 0, 0)

        Returns:
            ProjectedStars with valid stars clipped to image bounds
        """
        # project_stars_gnomonic expects degrees, catalog_stars is already in degrees
        result = project_stars_gnomonic(
            catalog_stars[:, :2], sensor.fov_deg, sensor.image_size, ra_0, dec_0, roll_deg
        )

        if result.shape[0] == 0:
            # No visible stars
            n = len(catalog_stars)
            return cls(
                pixel_coords=np.zeros((0, 2)),
                vmag=np.zeros(0),
                hr_id=np.zeros(0),
                valid=np.zeros(0, dtype=bool),
                indices=np.zeros(0, dtype=int),
                inertial_vectors=np.zeros((0, 3))
            )

        indices = result[:, 0].astype(int)
        u = result[:, 1]
        v = result[:, 2]

        pixel_coords = np.stack([u, v], axis=1)
        vmag = catalog_stars[indices, 2]
        hr_id = catalog_stars[indices, 3]
        valid = np.ones(len(indices), dtype=bool)

        # Compute inertial unit vectors for these stars
        ra_rad = np.deg2rad(catalog_stars[indices, 0])
        dec_rad = np.deg2rad(catalog_stars[indices, 1])
        inertial = np.stack([
            np.cos(dec_rad) * np.cos(ra_rad),
            np.cos(dec_rad) * np.sin(ra_rad),
            np.sin(dec_rad)
        ], axis=1)

        return cls(pixel_coords, vmag, hr_id, valid, indices, inertial_vectors=inertial)

    def reproject(self, A_BI: np.ndarray, sensor, ra_0: float = 0.0,
                  dec_0: float = 0.0, roll_deg: float = 0.0) -> 'ProjectedStars':
        """Reproject stars using a new rotation matrix.

        Rotates the stored inertial vectors by A_BI to get body-frame vectors,
        then reprojects onto the image plane.

        @param A_BI: rotation matrix from ICRF to body frame (3x3)
        @param sensor: SensorParams instance
        @param ra_0, dec_0: optical axis center in degrees
        @param roll_deg: rotation about optical axis in degrees
        @return: new ProjectedStars with updated pixel_coords
        """
        if self.inertial_vectors is None or len(self.inertial_vectors) == 0:
            return self

        # Rotate inertial vectors to body frame
        s_B = self.inertial_vectors @ A_BI.T  # (N, 3) @ (3, 3) = (N, 3)

        # Extract body-frame RA/Dec
        x, y, z = s_B[:, 0], s_B[:, 1], s_B[:, 2]
        dec_rad = np.arcsin(np.clip(z, -1.0, 1.0))
        ra_rad = np.arctan2(y, x) % (2 * np.pi)

        ra_deg = np.rad2deg(ra_rad)
        dec_deg = np.rad2deg(dec_rad)

        # Build synthetic catalog [ra_deg, dec_deg, vmag, hr_id]
        synthetic = np.stack([ra_deg, dec_deg, self.vmag, self.hr_id], axis=1)

        # Re-project with updated RA/Dec but same optical axis
        result = project_stars_gnomonic(
            synthetic[:, :2], sensor.fov_deg, sensor.image_size, ra_0, dec_0, roll_deg
        )

        if result.shape[0] == 0:
            return ProjectedStars(
                pixel_coords=np.zeros((0, 2)),
                vmag=self.vmag,
                hr_id=self.hr_id,
                valid=np.zeros(0, dtype=bool),
                indices=self.indices,
                inertial_vectors=self.inertial_vectors
            )

        indices = result[:, 0].astype(int)
        u = result[:, 1]
        v = result[:, 2]
        pixel_coords = np.stack([u, v], axis=1)
        valid = np.ones(len(indices), dtype=bool)

        return ProjectedStars(
            pixel_coords=pixel_coords,
            vmag=self.vmag[indices],
            hr_id=self.hr_id[indices],
            valid=valid,
            indices=self.indices[indices],
            inertial_vectors=self.inertial_vectors[indices]
        )
