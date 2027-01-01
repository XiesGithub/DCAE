"""Compare fixed epochs and selection budgets from verified, saved USOD evaluations."""

import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from usod.compare import _bootstrap_ci95, _rows
from usod.compare_s06 import CHANNELS, SCORES, _image

BOOTSTRAP = dict(seed=0, resamples=10_000, unit="matched image")


def _measure(paths, folders):
    rows = {key: _rows(folder) for key, folder in folders.items()}
    if not paths or any(len(records) != len(paths) for records in rows.values()):
        raise ValueError("Incomplete paired evaluations")

    def collect(i):
        records = {key: data[i] for key, data in rows.items()}
        return _image(paths[i], records, folders, 0.0067)[0]

    scores = {key: np.empty((len(paths), len(SCORES))) for key in folders}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, values in enumerate(pool.map(collect, range(len(paths)))):
            for key, vector in values.items():
                scores[key][i] = vector
            if (i + 1) % 250 == 0:
                print(f"Paired stream and RGB statistics {i + 1}/{len(paths)}")
    return scores


def _paired(diff):
    # A perfectly reconstructed channel has infinite PSNR and no finite contrast.
    finite = np.isfinite(diff).all(axis=0)
    keys = [k for k, ok in zip(SCORES, finite) if ok]
    if set(SCORES) - set(keys) - set(CHANNELS):
        raise ValueError("Non-finite compression metric")
    values = diff[:, finite]
    return dict(delta=dict(zip(keys, values.mean(axis=0).tolist())),
                ci95=_bootstrap_ci95(values, keys, BOOTSTRAP),
                rd_lower=int((diff[:, SCORES.index("rd")] < 0).sum()))


def compare_epochs(out, groups, trials):
    paths = groups["valid"]
    summaries, selected, folders = {}, {}, {}
    for name, trial in trials.items():
        old, best = trial["old_epoch"], trial["best_epoch"]
        selected[name] = dict(old_epoch=old, best_epoch=best)
        summaries[name] = {}
        for epoch in sorted({10, 15, old, best}):
            folders[name, epoch] = trial["evaluations"][epoch]

    scores = _measure(paths, folders)
    with (out / "paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "model", "epoch", *SCORES])
        for i, path in enumerate(paths):
            for (name, epoch), values in scores.items():
                writer.writerow([path.name, name, epoch, *values[i]])
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "epoch", "old_best", "new_best", "selection_rd", *SCORES, "evaluation"])
        for (name, epoch), values in scores.items():
            trial = trials[name]
            record = trial["history"][epoch - 1]
            if record["epoch"] != epoch:
                raise ValueError(f"History mismatch for {name} epoch {epoch}")
            proxy = record["selection"]["loss"]
            means = [None if np.isposinf(v) else v for v in values.mean(axis=0).tolist()]
            folder = str(folders[name, epoch])
            summaries[name][str(epoch)] = dict(zip(SCORES, means), selection_rd=proxy, evaluation=folder)
            writer.writerow([name, epoch, epoch == trial["old_epoch"], epoch == trial["best_epoch"],
                             proxy, *means, folder])

    fixed, budget, matched, did = {}, {}, {}, {}
    with np.errstate(invalid="ignore"):
        changes = {k: scores[k, 15] - scores[k, 10] for k in trials}
        for k, sel in selected.items():
            fixed[k] = _paired(changes[k])
            budget[k] = _paired(scores[k, sel["best_epoch"]] - scores[k, sel["old_epoch"]])
        for k in ("S06", "S04"):
            ref = k + "_control"
            matched[k] = {str(e): _paired(scores[k, e] - scores[ref, e]) for e in (10, 15)}
            for key in ("old_epoch", "best_epoch"):
                matched[k][key] = _paired(scores[k, selected[k][key]] - scores[ref, selected[ref][key]])
            # Resample each image's four-way contrast, never the four means independently.
            did[k] = _paired(changes[k] - changes[ref])
    result = dict(summaries=summaries, selected=selected, fixed=fixed, budget=budget, matched=matched,
                  difference_in_differences=did, count=len(paths), bootstrap=BOOTSTRAP, lmbda=0.0067)
    (out / "results.md").write_text(_report(result), encoding="utf-8")
    return result


def _row(label, pair):
    d, (lo, hi) = pair["delta"], pair["ci95"]["rd"]
    return (f"| {label} | {d['bpp']:+.8f} | {d['y_bpp']:+.8f} | {d['z_bpp']:+.8f} | "
            f"{d['psnr']:+.6f} | {d['ms_ssim']:+.8f} | {d['rd']:+.8f} [{lo:+.8f}, {hi:+.8f}] |")


def _report(result):
    lines = [
        "# USOD · DCAE-MSE λ=0.0067 · 训练 10 轮与 15 轮的比较", "",
        "固定轮次直接比较第 15 轮与第 10 轮。选优行用 15 轮预算的入选模型减去 10 轮预算的入选模型。"
        "各组按训练上限内最低的留出集估计 RD 选模，"
        "S04 从第 1 轮起选，S06 从第 2 轮起选。留出集中心裁剪的似然估计仅用于选模。"
        f"实测取 valid 的 {result['count']:,} 张全图，按图等权平均。"
        "实际 bpp 包括 y、z 与 12 字节头。每张图 RD = bpp + 0.0067 × 255² × 10^(−RGB PSNR/10)，越低越好。",
        "", "## 续训变化", "",
    ]
    header = [
        "| 比较 | Δbpp | Δy bpp | Δz bpp | ΔPSNR (dB) | ΔMS-SSIM | 实测 ΔRD [95% 区间] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(header)
    for name, sel in result["selected"].items():
        lines.append(_row(f"{name} 固定 15 − 10", result["fixed"][name]))
        lines.append(_row(f"{name} 选优 {sel['best_epoch']} − {sel['old_epoch']}", result["budget"][name]))
    lines.extend(["", "## 主组减对照", "",
                  "S04 考察双路调制与无调制熵模型的差异。S06 考察加入光谱门控和浅层补丁的增量。"
                  "差中之差为主组第 15 轮减第 10 轮的变化，再减去对照组同期变化。", "", *header])
    for stage, pairs in result["matched"].items():
        for key, label in (("10", "第 10 轮"), ("15", "第 15 轮"),
                           ("old_epoch", "10 轮预算选优"), ("best_epoch", "15 轮预算选优")):
            lines.append(_row(f"{stage} {label}", pairs[key]))
        lines.append(_row(f"{stage} 差中之差", result["difference_in_differences"][stage]))
    lines.append("")
    for stage, pair in result["difference_in_differences"].items():
        lo, hi = pair["ci95"]["rd"]
        trend = "主组相对对照改善" if hi < 0 else "主组相对对照变差" if lo > 0 else "相对变化方向尚不确定"
        pair15 = result["matched"][stage]
        lines.append(f"- {stage} 续训五轮后，{trend}。第 15 轮的主组与对照实测 RD 差为 "
                     f"{pair15['15']['delta']['rd']:+.8f}，按 15 轮预算选优后为 "
                     f"{pair15['best_epoch']['delta']['rd']:+.8f}。")
    lines.extend([
        "", "区间按同一图像的配对差或四项差值重采样 10,000 次，种子 0，取 95% 百分位区间。"
        "区间仅反映固定权重的图像抽样波动，未校正多重比较。两次选中同一轮时差值按定义为零。",
        "", "## 各轮留出集估计与验证集实测", "",
        "| 组别 | 轮次 | 留出估计 RD | 实测 RD | bpp | y bpp | z bpp | RGB PSNR | R | G | B | MS-SSIM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, epochs in result["summaries"].items():
        for epoch, s in epochs.items():
            psnr = " | ".join(f"{s[k]:.6f}" if s[k] is not None else "+∞" for k in ("psnr", *CHANNELS))
            lines.append(f"| {name} | {epoch} | {s['selection_rd']:.8f} | {s['rd']:.8f} | {s['bpp']:.8f} | "
                         f"{s['y_bpp']:.8f} | {s['z_bpp']:.8f} | {psnr} | {s['ms_ssim']:.8f} |")
    lines.extend(["", "PSNR 以 dB 计。详见 [summary.csv](summary.csv) 和 [paired.csv](paired.csv)。"])
    return "\n".join(lines) + "\n"
