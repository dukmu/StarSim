"""Star catalog loaders."""

from abc import ABC, abstractmethod
import gzip
from pathlib import Path
import pandas as pd
import numpy as np


class StarCatalog(ABC):
    """Abstract base class for star catalogs."""

    @abstractmethod
    def load(self) -> np.ndarray:
        """Load catalog stars.

        Returns:
            ndarray of shape (N, 4) with columns [ra_deg, dec_deg, magnitude, source_id].
            Magnitude passband and source ID are specific to the catalog.
        """
        pass

    def to_unit_sphere(self, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        """Convert RA/Dec (degrees) to unit sphere coordinates (x, y, z)."""
        return sky_vectors(ra_deg, dec_deg)

    def to_ra_dec(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple:
        """Convert unit sphere coords back to RA/Dec in degrees."""
        dec_rad = np.arcsin(np.clip(z, -1.0, 1.0))
        ra_rad = np.arctan2(y, x)
        # Wrap RA to [0, 2π]
        ra_rad = ra_rad % (2 * np.pi)
        return np.rad2deg(ra_rad), np.rad2deg(dec_rad)


class SAOCatalog(StarCatalog):
    """Read I/131A, normalized CSV, or StarSim's legacy Cartesian CSV."""

    def __init__(self, path):
        self.path = path

    def load(self) -> np.ndarray:
        if is_csv(self.path):
            df = pd.read_csv(self.path, dtype={'source_id': str, 'HR': str})
            if 'source_id' in df:
                return csv_table(df)
            ra, dec = self.to_ra_dec(df['x'].to_numpy(), df['y'].to_numpy(), df['z'].to_numpy())
            return catalog_array(np.column_stack((ra, dec, df['Vmag'])), df['HR'])

        rows = []
        with open_catalog_text(self.path) as source:
            for line in source:
                if line[6:7] == 'D' or not line.strip():
                    continue
                source_id = int(line[:6])
                mag = float(line[80:84].strip() or '99.9')
                if mag < 99:
                    ra = np.rad2deg(float(line[183:193])) % 360
                    dec = np.rad2deg(float(line[193:204]))
                    rows.append((source_id, ra, dec, mag))
        return native_rows(rows)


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


class CSVStarCatalog(StarCatalog):
    """Read the shared simulator catalog with exact string source IDs."""

    def __init__(self, path):
        self.path = path

    def load(self) -> np.ndarray:
        return csv_table(pd.read_csv(self.path, dtype={'source_id': str}))


class HipparcosCatalog(StarCatalog):
    """Read native I/239 hip_main records (ICRS, J1991.25) or normalized CSV."""

    def __init__(self, path):
        self.path = path

    def load(self) -> np.ndarray:
        if is_csv(self.path):
            return CSVStarCatalog(self.path).load()
        rows = []
        with open_catalog_text(self.path) as source:
            for line in source:
                fields = line.split('|', 14)
                if fields[0] != 'H' or len(fields) < 10:
                    raise ValueError('Expected native Hipparcos I/239 records')
                if all(fields[i].strip() for i in (5, 8, 9)):
                    rows.append((int(fields[1]), float(fields[8]), float(fields[9]), float(fields[5])))
        return native_rows(rows)


def is_csv(path):
    return Path(path).name.lower().endswith(('.csv', '.csv.gz'))


def open_catalog_text(path):
    if str(path).endswith('.gz'):
        return gzip.open(path, 'rt', encoding='ascii')
    return open(path, encoding='ascii')


def native_rows(rows):
    if not rows:
        raise ValueError('Catalog has no valid positions with magnitudes')
    ids, ra, dec, mag = zip(*rows)
    return catalog_array(np.column_stack((ra, dec, mag)), ids)


def csv_table(table):
    mag_key = 'magnitude' if 'magnitude' in table else 'phot_g_mean_mag'
    return catalog_array(table[['ra', 'dec', mag_key]].to_numpy(dtype=float), table['source_id'])


def catalog_array(columns, source_ids):
    columns = np.asarray(columns, dtype=float)
    ids = [str(value).strip() for value in source_ids]
    if (not len(ids) or not np.isfinite(columns).all()
            or (np.abs(columns[:, 1]) > 90.000001).any()
            or any(value in ('', 'nan', '<NA>', 'None') for value in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Catalog requires finite sky positions, magnitudes and unique source IDs')
    stars = np.empty((len(ids), 4), dtype=object)
    stars[:, :3] = columns
    stars[:, 3] = ids
    return stars


CATALOG_READERS = {'sao': SAOCatalog, 'hip': HipparcosCatalog, 'hipparcos': HipparcosCatalog,
                   'csv': CSVStarCatalog, 'gaia': CSVStarCatalog}


def load_catalog(config, seed=None):
    """Resolve a catalog configuration for either renderer."""
    cfg = config['catalog']
    kind = cfg['type'].lower()
    if kind == 'random':
        stars = RandomCatalog(n_stars=cfg.get('n_stars', 5000), seed=seed).load()
        path = None
    else:
        if kind not in CATALOG_READERS:
            raise ValueError(f'Unknown catalog type: {kind}')
        path = Path(__file__).resolve().parents[1] / cfg['path']
        if not path.is_file():
            hint = ''
            if kind in ('hip', 'hipparcos') and path.name == 'hipparcos_v6p2.csv':
                hint = '\nRun python utils/download_catalog.py hip --max-mag 6.2 --output assets/hipparcos_v6p2.csv'
            raise FileNotFoundError(f'Catalog file missing: {path}{hint}')
        stars = CATALOG_READERS[kind](path).load()
    if 'max_mag' in cfg:
        stars = stars[np.asarray(stars[:, 2], dtype=float) <= cfg['max_mag']]
        if not len(stars):
            raise ValueError('Catalog magnitude filter removed all sources')
    return stars, path


def sky_vectors(ra_deg, dec_deg):
    """ICRS directions as Cartesian unit vectors."""
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    return np.stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), axis=-1)


def camera_basis(ra_deg, dec_deg, roll_deg):
    """Rows are camera +x, +y and boresight in ICRS."""
    ra, dec, roll = np.deg2rad([ra_deg, dec_deg, roll_deg])
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    north = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    c, s = np.cos(roll), np.sin(roll)
    return np.stack((c * east - s * north, s * east + c * north, sky_vectors(ra_deg, dec_deg)))


def focal_pixels(fov_deg, image_size):
    return (image_size / 2) / np.tan(np.deg2rad(fov_deg) / 2)


def project_camera_vectors(vectors, fov_deg, image_size):
    """Project positive-depth camera directions, with NaN behind the focal plane."""
    xy = np.full((len(vectors), 2), np.nan)
    front = vectors[:, 2] > 0
    xy[front] = focal_pixels(fov_deg, image_size) * vectors[front, :2] / vectors[front, 2, None] + image_size / 2
    return xy


def project_stars_gnomonic(stars, fov, image_size, ra_0, dec_0, roll_deg=0.0):
    """Return catalog row index and zero-based pixel position for in-frame stars."""
    vectors = sky_vectors(stars[:, 0], stars[:, 1])
    xy = project_camera_vectors(vectors @ camera_basis(ra_0, dec_0, roll_deg).T, fov, image_size)
    keep = np.all((xy >= 0) & (xy < image_size), axis=1)
    return np.column_stack((np.flatnonzero(keep), xy[keep]))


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
        radec = np.asarray(catalog_stars[:, :2], dtype=float)
        result = project_stars_gnomonic(radec, sensor.fov_deg, sensor.image_size, ra_0, dec_0, roll_deg)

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
        vmag = np.asarray(catalog_stars[indices, 2], dtype=float)
        hr_id = catalog_stars[indices, 3]
        valid = np.ones(len(indices), dtype=bool)

        # Compute inertial unit vectors for these stars
        inertial = sky_vectors(*radec[indices].T)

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

        # Re-project with updated RA/Dec but same optical axis
        result = project_stars_gnomonic(
            np.column_stack((ra_deg, dec_deg)), sensor.fov_deg, sensor.image_size, ra_0, dec_0, roll_deg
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
