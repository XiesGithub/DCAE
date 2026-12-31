"""Compare paired USOD evaluations and verify the frozen hyperprior bitstreams."""

import csv
import struct
from pathlib import Path

import numpy as np

METRICS = ("bpp", "psnr", "ms_ssim")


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
    delta = {k: after[k] - before[k] for k in METRICS}
    return dict(
        before=before, after=after, delta=delta, best=best, paired=paired, bytes=sizes,
        bpp_change_percent=100 * delta["bpp"] / before["bpp"],
    )


def _paired_ci95(before_dir, after_dir, delta, bootstrap):
    """Resample matched images as in S02, in small batches with the same seed."""
    old, new = _rows(before_dir), _rows(after_dir)
    differences = np.array([
        [float(b[k]) - float(a[k]) for k in METRICS] for a, b in zip(old, new)
    ])
    if not np.allclose(differences.mean(axis=0), [delta[k] for k in METRICS], atol=1e-12, rtol=0):
        raise ValueError("Per-image differences disagree with the codec summaries")
    return _bootstrap_ci95(differences, METRICS, bootstrap)


def _bootstrap_ci95(differences, metrics, bootstrap):
    """Bootstrap per-image deltas, keeping paired observations together."""
    rng = np.random.default_rng(bootstrap["seed"])
    means = np.empty((bootstrap["resamples"], len(metrics)))
    for start in range(0, len(means), 100):
        batch = means[start:start + 100]
        indexes = rng.integers(len(differences), size=(len(batch), len(differences)))
        batch[:] = differences[indexes].mean(axis=1)
    bounds = np.percentile(means, [2.5, 97.5], axis=0)
    return dict(zip(metrics, bounds.T.tolist()))


def compare_s03(out, reference_dirs, summaries, best):
    """Compare S03 against both verified references. Each delta is S03 minus reference."""
    bootstrap = dict(seed=0, resamples=10_000, unit="image pair")
    sizes, comparisons = {}, {}
    for ref in ("S01", "S02"):
        folder = reference_dirs[ref]
        pair = compare(folder, out / "after", summaries[ref], summaries["S03"], best)
        sizes[ref], sizes["S03"] = pair["bytes"]["before"], pair["bytes"]["after"]
        comparisons[ref] = {k: pair[k] for k in ("delta", "bpp_change_percent", "paired")}
        comparisons[ref]["ci95"] = _paired_ci95(folder, out / "after", pair["delta"], bootstrap)

    lines = [
        "# S03 全局水体风格字典调制实测",
        "",
        f"S03 第 {best['epoch']} 轮的留出集 RD 最低，为 {best['selection']['loss']:.8f}。"
        f"三个模型均按 {summaries['S03']['successful']} 张独立验证图逐图等权平均。",
        "",
        "| 实验 | 实际 bpp | RGB PSNR (dB) | MS-SSIM | y 字节 | 文件总字节 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("S01", "S02", "S03"):
        s = summaries[name]
        lines.append(
            f"| {name} | {s['bpp']:.8f} | {s['psnr']:.6f} | {s['ms_ssim']:.8f} | "
            f"{sizes[name]['y']} | {sizes[name]['total']} |"
        )
    lines.extend([
        "",
        f"三组超先验 z 载荷逐图逐字节相同，共 {sizes['S03']['z']} 字节。"
        f"每组文件头共 {sizes['S03']['header']} 字节。",
        "",
        "| 差值 | 实际 bpp | RGB PSNR (dB) | MS-SSIM | 相对码率变化 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for ref, pair in comparisons.items():
        cells = []
        for key, precision in zip(METRICS, (8, 6, 8)):
            lo, hi = pair["ci95"][key]
            cells.append(f"{pair['delta'][key]:+.{precision}f} [{lo:+.{precision}f}, {hi:+.{precision}f}]")
        lines.append(f"| S03 − {ref} | {' | '.join(cells)} | {pair['bpp_change_percent']:+.4f}% |")
    lines.extend([
        "",
        f"方括号为按图像配对有放回重采样 {bootstrap['resamples']:,} 次所得的均值差 95% 百分位区间"
        f"（种子 {bootstrap['seed']}），仅反映固定权重下的图像抽样波动。",
        "λ=0.0067 为单个工作点，无法据此计算 BD-rate。",
    ])
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(summaries=summaries, best=best, bytes=sizes, comparisons=comparisons, bootstrap=bootstrap)
