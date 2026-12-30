"""Compare paired USOD evaluations and verify the frozen hyperprior bitstreams."""

import csv
import struct
from pathlib import Path


def _rows(folder):
    with (folder / "metrics_per_image.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _check_stream(folder, row, totals):
    path = folder / "bin" / Path(row["image"]).with_suffix(".bin")
    data = path.read_bytes()
    if len(data) < 12 or len(data) != int(row["bitstream_bytes"]):
        raise ValueError(f"Unexpected stream size in {path}")
    h, w, y = struct.unpack_from(">HHI", data)
    if (h, w) != (int(row["height"]), int(row["width"])) or not 0 < y < len(data) - 12:
        raise ValueError(f"Invalid dimensions or y length in {path}")
    z, = struct.unpack_from(">I", data, 8 + y)
    if 12 + y + z != len(data):
        raise ValueError(f"Invalid z length in {path}")
    totals["header"] += 12
    totals["y"] += y
    totals["z"] += z
    totals["total"] += len(data)
    return data[12 + y:]


def compare(before_dir, after_dir, before, after, best):
    """Use verified actual-file summaries. All changes are after minus before."""
    old, new = _rows(before_dir), _rows(after_dir)
    if not len(old) == len(new) == before["successful"] == after["successful"]:
        raise ValueError("Inconsistent paired image counts")
    sizes = {k: dict(header=0, y=0, z=0, total=0) for k in ("before", "after")}
    paired = dict(bpp_lower=0, psnr_higher=0, ms_ssim_higher=0)
    for a, b in zip(old, new):
        if any(a[k] != b[k] for k in ("image", "width", "height")):
            raise ValueError(f"Unmatched image or dimensions for {a['image']}")
        z = _check_stream(before_dir, a, sizes["before"])
        if z != _check_stream(after_dir, b, sizes["after"]):
            raise ValueError(f"Changed z stream for {a['image']}")
        paired["bpp_lower"] += float(b["bpp"]) < float(a["bpp"])
        paired["psnr_higher"] += float(b["psnr"]) > float(a["psnr"])
        paired["ms_ssim_higher"] += float(b["ms_ssim"]) > float(a["ms_ssim"])
    delta = {k: after[k] - before[k] for k in ("bpp", "psnr", "ms_ssim")}
    return dict(
        before=before, after=after, delta=delta, best=best, paired=paired, bytes=sizes,
        bpp_change_percent=100 * delta["bpp"] / before["bpp"],
    )
