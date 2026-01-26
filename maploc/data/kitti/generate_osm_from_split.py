"""
Generate KITTI OSM tiles using a split file (e.g., test*.txt) that lists frames.
This is standalone (can be run with `python generate_osm_from_split.py`).

Example:
    python maploc/data/kitti/generate_osm_from_split.py \
        --data_dir /data/huikong/dongcan/kitti \
        --split_file /data/huikong/dongcan/kitti/test.txt \
        --osm_path /data/huikong/dongcan/kitti/karlsruhe.osm \
        --output /data/huikong/dongcan/kitti/tiles.pkl \
        --ppm 2

Requirements:
- The split file lines follow the repository format, e.g.:
      2011_09_26/2011_09_26_drive_0001_sync/image_02/data/0000000000.png
- Corresponding OXTS files must exist under:
      <data_dir>/<date>/<drive>/oxts/data/*.txt
"""

import argparse
import sys
from pathlib import Path
import numpy as np

# Make the repo root importable when run as a script
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maploc.utils.geo import BoundaryBox, Projection  # type: ignore
from maploc.osm.tiling import TileManager  # type: ignore
from maploc.utils.io import download_file, DATA_URL  # type: ignore
from maploc.data.kitti.utils import parse_split_file, parse_gps_file  # type: ignore


def collect_oxts_files(data_dir: Path, split_file: Path):
    names, _ = parse_split_file(split_file)
    # names are tuples like (date, drive, frame.png)
    oxts_paths = []
    for date, drive, _ in names:
        oxts_dir = data_dir / date / drive / "oxts/data"
        if not oxts_dir.exists():
            raise FileNotFoundError(f"Missing oxts folder: {oxts_dir}")
        oxts_paths.extend(sorted(oxts_dir.glob("*.txt")))
    if not oxts_paths:
        raise FileNotFoundError(f"No oxts files found for split {split_file}")
    return oxts_paths


def build_tiles(oxts_paths, osm_path: Path, output_path: Path, tile_margin: int, ppm: int):
    all_latlon = [parse_gps_file(p)[0] for p in oxts_paths]
    all_latlon = np.stack(all_latlon)
    projection = Projection.from_points(all_latlon)
    all_xy = projection.project(all_latlon)
    bbox_map = BoundaryBox(all_xy.min(0), all_xy.max(0)) + tile_margin

    tile_manager = TileManager.from_bbox(
        projection,
        bbox_map,
        ppm,
        path=osm_path,
    )
    tile_manager.save(output_path)
    print(f"Saved tiles to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate OSM tiles from a KITTI split file.")
    parser.add_argument("--data_dir", type=Path, required=True, help="Root KITTI dir (contains 2011_*/.../oxts/data)")
    parser.add_argument("--split_file", type=Path, required=True, help="Path to split file (e.g., test.txt)")
    parser.add_argument("--osm_path", type=Path, default=None, help="Path to karlsruhe.osm; auto-download if missing")
    parser.add_argument("--output", type=Path, default=None, help="Output tiles.pkl; default: <data_dir>/tiles.pkl")
    parser.add_argument("--ppm", type=int, default=2, help="Pixels per meter for tiling")
    parser.add_argument("--tile_margin", type=int, default=512, help="Extra margin (meters) around bbox")
    args = parser.parse_args()

    data_dir = args.data_dir
    split_file = args.split_file
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    osm_path = args.osm_path if args.osm_path is not None else data_dir / "karlsruhe.osm"
    if not osm_path.exists():
        print(f"Downloading OSM to {osm_path} ...")
        download_file(DATA_URL + "/osm/karlsruhe.osm", osm_path)
    if not osm_path.exists():
        raise FileNotFoundError(f"OSM file not found at {osm_path}")

    output_path = args.output if args.output is not None else data_dir / "tiles.pkl"

    oxts_paths = collect_oxts_files(data_dir, split_file)
    build_tiles(oxts_paths, osm_path, output_path, tile_margin=args.tile_margin, ppm=args.ppm)


if __name__ == "__main__":
    main()
