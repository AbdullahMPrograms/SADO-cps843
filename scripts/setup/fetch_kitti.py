"""Download KITTI raw sequences and keep only the parts SADO needs.

KITTI raw archives hold four cameras plus lidar. SADO is a monocular system,
so it needs one camera. This tool downloads an archive, extracts the left
colour camera (`image_02`), the timestamps, the calibration and the 3D object
labels, then deletes the archive. A 616 MB download becomes about 60 MB on
disk.

Licence: KITTI raw data is CC BY-NC-SA 3.0. Non-commercial use only. Cite
Geiger et al., "Vision meets Robotics: The KITTI Dataset" (IJRR 2013).

Usage:
    python scripts/setup/fetch_kitti.py --sequences 0005 0091
    python scripts/setup/fetch_kitti.py --list
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from sado.paths import KITTI

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
DATE = "2011_09_26"

# Sequences chosen for SADO: city driving with pedestrians and lead vehicles.
# `frames` and `mb` are approximate and only guide the download prompt.
CATALOGUE: dict[str, dict] = {
    "0005": {"frames": 154, "mb": 616, "note": "city, parked cars, few pedestrians"},
    "0009": {"frames": 447, "mb": 1708, "note": "city, busy, many pedestrians"},
    "0091": {"frames": 340, "mb": 1354, "note": "city, pedestrians crossing"},
    "0013": {"frames": 144, "mb": 570, "note": "city, cyclists"},
    "0014": {"frames": 314, "mb": 1250, "note": "city, dense traffic"},
    # Roads with lane paint, for lane tracking. 0101 has no object labels on the KITTI server.
    "0015": {"frames": 297, "mb": 1150, "note": "road, lane paint, traffic"},
    "0028": {"frames": 430, "mb": 1819, "note": "rural road, curves"},
    "0101": {"frames": 936, "mb": 3449, "note": "motorway, curves, no object labels"},
}

# Only these paths survive extraction. Everything else is lidar data or the
# three cameras SADO does not use.
#
# The match is on the FULL member path, so "image_02/timestamps.txt" is kept
# but "image_00/timestamps.txt" is not. An earlier version matched the bare
# filename and so recreated all four camera folders just to hold their
# timestamps, leaving 12 near-empty directories behind.
# oxts/ is the GPS/IMU pose of the car in every frame (a few hundred kB). It gives
# the path the car really drove, the ground truth for lane and path evaluation.
KEEP_PREFIXES = ("image_02/", "oxts/")


def _progress(label: str):
    def hook(block: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        done = min(block * block_size, total)
        pct = 100 * done / total
        bar = "=" * int(pct / 2.5)
        sys.stdout.write(f"\r  {label} [{bar:<40}] {pct:5.1f}%  {done / 1048576:7.1f} MB")
        sys.stdout.flush()

    return hook


def download(url: str, dest: Path, label: str) -> bool:
    """Download `url` to `dest`. A `.part` file left by an interrupted run is resumed, not restarted."""
    if dest.exists():
        print(f"  {label}: already present, skipping")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    try:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req) as resp:
            if have and resp.status != 206:  # server ignored the range: start again
                have = 0
            total = have + int(resp.headers.get("Content-Length", 0))
            hook = _progress(label)
            with tmp.open("ab" if have else "wb") as out:
                done = have
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    hook(done, 1, total)
        tmp.rename(dest)
        print()
        return True
    except Exception as e:  # noqa: BLE001 - report and continue with other files
        if getattr(e, "code", None) == 416:  # range past the end: the .part file is already complete
            tmp.rename(dest)
            return True
        print(f"\n  {label}: FAILED {type(e).__name__}: {e} (partial file kept, run again to resume)")
        return False


def extract_subset(zip_path: Path, out_root: Path) -> int:
    """Extract only the camera, timestamps and pose entries. Return file count."""
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            if not any(p in member for p in KEEP_PREFIXES):
                continue
            target = out_root / member
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def fetch_sequence(seq: str, root: Path, keep_zip: bool) -> None:
    drive = f"{DATE}_drive_{seq}"
    print(f"\n[{seq}] {CATALOGUE.get(seq, {}).get('note', '')}")

    sync_zip = root / "_archives" / f"{drive}_sync.zip"
    if download(f"{BASE}/{drive}/{drive}_sync.zip", sync_zip, f"{seq} images"):
        n = extract_subset(sync_zip, root)
        print(f"  extracted {n} files")
        if not keep_zip:
            sync_zip.unlink(missing_ok=True)
            print("  archive deleted")

    trk_zip = root / "_archives" / f"{drive}_tracklets.zip"
    if download(f"{BASE}/{drive}/{drive}_tracklets.zip", trk_zip, f"{seq} labels"):
        with zipfile.ZipFile(trk_zip) as zf:
            zf.extractall(root)
        if not keep_zip:
            trk_zip.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sequences", nargs="+", default=["0005"], help="drive numbers")
    ap.add_argument("--root", type=Path, default=KITTI)
    ap.add_argument("--keep-zip", action="store_true", help="do not delete archives")
    ap.add_argument("--list", action="store_true", help="show the catalogue and exit")
    args = ap.parse_args()

    if args.list:
        print(f"{'seq':>6} {'frames':>7} {'MB':>6}  note")
        for k, v in CATALOGUE.items():
            print(f"{k:>6} {v['frames']:>7} {v['mb']:>6}  {v['note']}")
        return

    args.root.mkdir(parents=True, exist_ok=True)

    # Calibration is shared by every sequence recorded on the same date. It is
    # what replaces our guessed field of view with the real intrinsics.
    calib_zip = args.root / "_archives" / f"{DATE}_calib.zip"
    print("[calibration]")
    if download(f"{BASE}/{DATE}_calib.zip", calib_zip, "calib"):
        with zipfile.ZipFile(calib_zip) as zf:
            zf.extractall(args.root)
        if not args.keep_zip:
            calib_zip.unlink(missing_ok=True)

    for seq in args.sequences:
        fetch_sequence(seq, args.root, args.keep_zip)

    archives = args.root / "_archives"
    if archives.exists() and not any(archives.iterdir()):
        archives.rmdir()

    total = sum(f.stat().st_size for f in args.root.rglob("*") if f.is_file())
    print(f"\ndone. {args.root} now holds {total / 1048576:.1f} MB")


if __name__ == "__main__":
    main()
