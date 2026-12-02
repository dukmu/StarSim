"""Download and normalize CDS SAO or Hipparcos files into a StarSim CSV."""

import argparse
import csv
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from StarSim.core.star_catalog import CATALOG_READERS, open_catalog_text

FILES = {'sao': ('I/131A/sao.dat.gz', 'sao.csv', 258997),
         'hip': ('I/239/hip_main.dat', 'hipparcos.csv', 118218)}
MIRRORS = ('https://cdsarc.cds.unistra.fr/ftp/',
           'https://vizier.cfa.harvard.edu/ftp/cats/')


def download(kind, directory):
    archive, _, records = FILES[kind]
    path = directory / Path(archive).name
    errors = []
    for host in MIRRORS:
        url = host + archive
        try:
            with urlopen(url, timeout=45) as source, path.open('wb') as target:
                shutil.copyfileobj(source, target)
            with open_catalog_text(path) as source:
                if sum(1 for _ in source) != records:
                    raise ValueError(f'Archive must contain {records} raw records')
            stars = CATALOG_READERS[kind](path).load()  # gzip CRC and expected columns
            return stars, url
        except (OSError, EOFError, ValueError) as error:
            errors.append(f'{url}: {error}')
    raise RuntimeError('Catalog download failed\n' + '\n'.join(errors))


def write_catalog(path, stars, max_mag):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, newline='', delete=False) as temporary:
        writer = csv.writer(temporary, lineterminator='\n')
        writer.writerow(('source_id', 'ra', 'dec', 'magnitude'))
        count = 0
        for ra, dec, mag, source_id in stars:
            if max_mag is None or mag <= max_mag:
                writer.writerow((source_id, f'{ra:.10f}', f'{dec:.10f}', f'{mag:.6f}'))
                count += 1
    temp = Path(temporary.name)
    if not count:
        temp.unlink()
        raise ValueError('No stars match the magnitude limit')
    temp.replace(path)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', choices=FILES)
    parser.add_argument('--input', type=Path, help='Convert a local original or normalized file')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-mag', type=float)
    args = parser.parse_args()
    path = args.output or ROOT / 'assets' / FILES[args.catalog][1]
    if args.input:
        stars = CATALOG_READERS[args.catalog](args.input).load()
        source = args.input
    else:
        with TemporaryDirectory(prefix='starsim-catalog-') as directory:
            stars, source = download(args.catalog, Path(directory))
    count = write_catalog(path, stars, args.max_mag)
    print(f'Wrote {count} sources from {source} to {path}')


if __name__ == '__main__':
    main()
