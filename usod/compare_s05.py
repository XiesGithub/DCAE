"""Paired S05 diagnostics from actual-file CSVs and saved RGB reconstructions."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from usod.compare import METRICS, _bootstrap_ci95, _check_stream, _rows

SCORES = (*METRICS, "rd", "r_mae", "g_mae", "b_mae", "weak_mae", "gradient_mae", "weak_gradient_mae")


def _rgb(path):
    with Image.open(path) as image:
        return np.ascontiguousarray(np.asarray(image.convert("RGB")).transpose(2, 0, 1), dtype=np.int16)


def _scores(src, weak, folder, row, lmbda):
    rec = _rgb(folder / "reconstructed_images" / row["image"])
    _, h, w = src.shape
    if rec.shape != src.shape or (h, w) != (int(row["height"]), int(row["width"])):
        raise ValueError(f"Mismatched dimensions for {folder / row['image']}")
    error = rec - src
    mae = np.abs(error).mean(axis=(1, 2))
    # Signed gradient differences equal gradients of the residual. Count each edge once.
    gradient = sum(np.abs(np.diff(error, axis=i)).sum(axis=(1, 2)) for i in (1, 2))
    gradient = gradient / ((h - 1) * w + h * (w - 1))
    bpp, psnr, ms_ssim = (float(row[key]) for key in METRICS)
    rd = bpp + lmbda * 255**2 * 10 ** (-psnr / 10)
    return [bpp, psnr, ms_ssim, rd, *mae, mae[weak], gradient.mean(), gradient[weak]]


def _means(scores):
    return dict(zip(SCORES, scores.mean(axis=0).tolist()))


def _compare(old, new, bootstrap):
    diff = new - old
    delta = _means(diff)
    return dict(
        count=len(diff), S01=_means(old), S05=_means(new), delta=delta,
        ci95=_bootstrap_ci95(diff, SCORES, bootstrap),
        bpp_change_percent=100 * delta["bpp"] / old[:, 0].mean().item(),
        rd_lower=int((diff[:, SCORES.index("rd")] < 0).sum()),
    )


def compare_s05(cfg, out, groups, summaries, best):
    """Reuse the S01 and S05 codec measurements. Only the color/detail errors are new."""
    paths = groups["valid"]
    folders = {"S01": Path(cfg["checkpoint"]).parent / "after", "S05": out / "after"}
    rows = {k: _rows(folder) for k, folder in folders.items()}
    for name, records in rows.items():
        if (summaries[name]["bpp_type"] != "actual_file" or summaries[name]["successful"] != len(paths)
                or [r["image"] for r in records] != [p.name for p in paths]):
            raise ValueError(f"Unmatched codec evaluation for {name}")

    sizes = {k: dict(header=0, y=0, z=0, total=0) for k in folders}
    scores = {k: np.empty((len(paths), len(SCORES))) for k in folders}
    imbalance, weak_channels = np.empty(len(paths)), []
    for i, path in enumerate(paths):
        src = _rgb(path)
        mu = src.mean(axis=(1, 2))
        weak = mu.argmin()
        weak_channels.append("RGB"[weak])
        imbalance[i] = (mu.max() - mu.min()) / mu.max() if mu.max() else 0
        for k, folder in folders.items():
            row = rows[k][i]
            _check_stream(folder, row, sizes[k])
            scores[k][i] = _scores(src, weak, folder, row, cfg["lmbda"])
        if (i + 1) % 250 == 0:
            print(f"S05 color and detail {i + 1}/{len(paths)}")

    measured = summaries.copy()
    for k, values in scores.items():
        means = _means(values)
        if not np.allclose([means[m] for m in METRICS], [summaries[k][m] for m in METRICS],
                           rtol=0, atol=1e-12):
            raise ValueError(f"Paired rows disagree with {k} summary")
        measured[k] = {**means, **summaries[k]}
    q75 = float(np.quantile(imbalance, 0.75))
    strong = imbalance >= q75
    old, new = scores["S01"], scores["S05"]
    with (out / "paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "weak", "imbalance", "strong"] +
                        [f"{k}_{m}" for k in ("S01", "S05", "delta") for m in SCORES])
        for i, path in enumerate(paths):
            writer.writerow([path.name, weak_channels[i], imbalance[i], int(strong[i]),
                             *old[i], *new[i], *(new[i] - old[i])])
    bootstrap = dict(seed=0, resamples=10_000, unit="image pair")
    result = dict(
        summaries=measured, best=best, bytes=sizes, bootstrap=bootstrap,
        lmbda=cfg["lmbda"], imbalance_q75=q75,
        comparisons={"S05 - S01": _compare(old, new, bootstrap),
                     "strong": _compare(old[strong], new[strong], bootstrap)},
    )
    (out / "results.md").write_text(_report(result), encoding="utf-8")
    return result


def _report(result):
    best, pairs = result["best"], result["comparisons"]
    full, strong = pairs["S05 - S01"], pairs["strong"]
    lines = [
        "# S05 光谱衰减先验注意力",
        "",
        f"第 {best['epoch']} 轮留出集估计 RD 最低（{best['selection']['loss']:.8f}）。"
        f"在 {full['count']:,} 张验证图上，S05 较 S01 的平均实际码率变化 "
        f"{full['bpp_change_percent']:+.4f}%，实测 RD 变化 {full['delta']['rd']:+.8f}，"
        f"其中 {full['rd_lower']:,} 张图的 RD 降低。",
        "",
        "| 权重 | 实际 bpp | RGB PSNR (dB) | MS-SSIM |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, s in sorted(result["summaries"].items()):
        lines.append(f"| {k} | {s['bpp']:.8f} | {s['psnr']:.6f} | {s['ms_ssim']:.8f} |")
    lines.extend([
        "",
        "S01 至 S04 直接引用已有全图记录。实际 bpp 包含 12 字节文件头。"
        f"对每幅图先计算 RD = bpp + {result['lmbda']} × 255² × 10^(−PSNR/10)，再逐图等权平均。"
        "单个 λ 无法估计 BD-rate。S05 与 S01 的差异包含新增注意力和额外微调，无法单独归因于注意力。",
        "",
        "## S05 减 S01 的配对差异",
        "",
        "读取双方已保存的 8 位重建 PNG，以原始水下 RGB 为目标。原图通道均值最小者为弱通道"
        "（并列按 RGB 顺序）。梯度 MAE 衡量水平和垂直相邻像素有符号差分的平均绝对误差，"
        "RGB 梯度对三通道等权。各项 MAE 以 8 位灰阶为单位，均与 RD 一样越低越好。",
        "",
        "色偏程度按原图最大与最小通道均值之差除以最大均值计算，全黑图记为零。"
        f"强色偏子集取不低于第 75 百分位（{result['imbalance_q75']:.6f}）的 {strong['count']:,} 张图。"
        "该分组仅描述响应失衡，受场景本色和照明影响。",
        "",
        "| 指标 | S01 全集 | S05 全集 | 全集差值 [95% 区间] | 强色偏差值 [95% 区间] |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    labels = ("bpp", "PSNR (dB)", "MS-SSIM", "RD", "R MAE", "G MAE", "B MAE",
              "弱通道 MAE", "RGB 梯度 MAE", "弱通道梯度 MAE")
    for key, label in zip(SCORES, labels):
        cells = []
        for pair in (full, strong):
            lo, hi = pair["ci95"][key]
            cells.append(f"{pair['delta'][key]:+.8f} [{lo:+.8f}, {hi:+.8f}]")
        lines.append(f"| {label} | {full['S01'][key]:.8f} | {full['S05'][key]:.8f} | "
                     f"{cells[0]} | {cells[1]} |")
    lines.append("")
    for key, label in (("weak_mae", "弱通道颜色"), ("weak_gradient_mae", "弱通道局部梯度")):
        lo, hi = strong["ci95"][key]
        trend = "降低" if hi < 0 else "升高" if lo > 0 else "变化方向不确定"
        lines.append(f"- 强色偏图像的{label}误差{trend}，平均变化 {strong['delta'][key]:+.6f}。")
    lines.extend([
        "",
        "区间来自 10,000 次按图配对重采样（种子 0），仅描述固定权重的图像抽样波动。"
        "颜色、梯度和子集分析为探索性比较，未校正多重检验。逐图值见 [paired.csv](paired.csv)。",
    ])
    return "\n".join(lines) + "\n"
