"""Paired USOD comparisons for joint conditioning and entropy-only fine-tuning."""

import numpy as np

from usod.compare import METRICS, _bootstrap_ci95, _check_stream, _rows

MODELS = ("S01", "S02", "S03", "control", "S04")
SCORES = (*METRICS, "rd")
PAIRS = [("S04", ref) for ref in MODELS[:-1]] + [("control", "S01")]


def compare_s04(out, folders, summaries, best, slices, *, histories=None):
    """Use original full-image files. Keep crop likelihoods separate from actual rates."""
    bootstrap = dict(seed=0, resamples=10_000, unit="image pair")
    sizes, scores, payloads, measured = {}, {}, {}, {}
    for name in MODELS:
        summary = summaries[name]
        rows = _rows(folders[name])
        if summary["bpp_type"] != "actual_file" or len(rows) != summary["successful"]:
            raise ValueError(f"Incomplete file evaluation for {name}")
        images = [(r["image"], r["width"], r["height"]) for r in rows]
        if name == "S01":
            reference = images
        elif images != reference:
            raise ValueError(f"Unmatched images or dimensions for {name}")
        sizes[name] = dict(header=0, y=0, z=0, total=0)
        payloads[name] = [_check_stream(folders[name], r, sizes[name]) for r in rows]
        if name in ("S02", "S03") and payloads[name] != payloads["S01"]:
            raise ValueError(f"Changed frozen hyperprior stream for {name}")
        metrics = np.array([[float(r[k]) for k in METRICS] for r in rows])
        if not np.allclose(metrics.mean(axis=0), [summary[k] for k in METRICS], rtol=0, atol=1e-12):
            raise ValueError(f"Incorrect codec means for {name}")
        # Invert each 8-bit RGB PSNR before averaging, never the aggregate PSNR.
        rd = metrics[:, 0] + 0.0067 * 255**2 * 10 ** (-metrics[:, 1] / 10)
        scores[name] = np.column_stack((metrics, rd))
        measured[name] = dict(summary, rd=float(rd.mean()))

    comparisons = {}
    for target, ref in PAIRS:
        diff = scores[target] - scores[ref]
        delta = dict(zip(SCORES, diff.mean(axis=0).tolist()))
        comparisons[f"{target} - {ref}"] = dict(
            delta=delta, ci95=_bootstrap_ci95(diff, SCORES, bootstrap),
            bpp_change_percent=100 * delta["bpp"] / measured[ref]["bpp"],
            byte_delta={k: sizes[target][k] - sizes[ref][k] for k in sizes[ref]},
            paired=dict(
                bpp_lower=int((diff[:, 0] < 0).sum()), psnr_higher=int((diff[:, 1] > 0).sum()),
                ms_ssim_higher=int((diff[:, 2] > 0).sum()), rd_lower=int((diff[:, 3] < 0).sum()),
                z_changed=sum(a != b for a, b in zip(payloads[target], payloads[ref])),
            ),
        )
    result = dict(summaries=measured, best=best, bytes=sizes, comparisons=comparisons,
                  bootstrap=bootstrap, slices=slices)
    if histories:
        joint, control = histories["S04"], histories["control"]
        if [r["epoch"] for r in joint] != [r["epoch"] for r in control]:
            raise ValueError("Unmatched training epochs")
        result["selection_by_epoch"] = [
            dict(epoch=a["epoch"], joint=a["selection"]["loss"], control=b["selection"]["loss"],
                 delta=a["selection"]["loss"] - b["selection"]["loss"])
            for a, b in zip(joint, control)
        ]
    (out / "results.md").write_text(_report(result), encoding="utf-8")
    return result


def _report(result):
    summaries, pairs, best = (result[k] for k in ("summaries", "comparisons", "best"))
    lines = [
        "# S04 联合调制与熵模型微调",
        "",
        f"按留出集估计 RD 最低选模，S04 选中第 {best['S04']['epoch']} 轮"
        f"（{best['S04']['selection']['loss']:.8f}），control 选中第 {best['control']['epoch']} 轮"
        f"（{best['control']['selection']['loss']:.8f}）。",
        "",
        "## 独立验证集全图实测",
        "",
        f"对 {summaries['S04']['successful']:,} 张图逐图等权平均。实际 bpp 包括每张 12 字节文件头。"
        "逐图用实际 bpp + 0.0067 × 255² × 10^(−PSNR/10) 计算实测 RD，PSNR 取自 8 位 RGB 重建。"
        "RD 越低越好。单个 λ 无法估计 BD-rate。",
        "",
        "| 模型 | 实际 bpp | PSNR (dB) | MS-SSIM | 实测 RD | y 字节 | z 字节 | 头字节 | 总字节 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in MODELS:
        s, size = summaries[name], result["bytes"][name]
        lines.append(
            f"| {name} | {s['bpp']:.8f} | {s['psnr']:.6f} | {s['ms_ssim']:.8f} | {s['rd']:.8f} | "
            f"{size['y']} | {size['z']} | {size['header']} | {size['total']} |"
        )
    lines.extend([
        "",
        "| 差值 | 实际 bpp | PSNR (dB) | MS-SSIM | 实测 RD | 相对码率变化 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair, stats in pairs.items():
        cells = []
        for key, precision in zip(SCORES, (8, 6, 8, 8)):
            lo, hi = stats["ci95"][key]
            cells.append(f"{stats['delta'][key]:+.{precision}f} [{lo:+.{precision}f}, {hi:+.{precision}f}]")
        lines.append(f"| {pair} | {' | '.join(cells)} | {stats['bpp_change_percent']:+.4f}% |")
    lines.extend([
        "",
        "方括号为按图像配对重采样 10,000 次的均值差 95% 百分位区间（种子 0）。"
        "区间仅反映固定权重下的图像抽样波动，未涵盖重新训练的差异。",
        "",
        "| 差值 | Δy 字节 | Δz 字节 | Δ总字节 | z 载荷变化图数 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for pair, stats in pairs.items():
        d = stats["byte_delta"]
        lines.append(
            f"| {pair} | {d['y']:+d} | {d['z']:+d} | {d['total']:+d} | {stats['paired']['z_changed']} |"
        )
    lines.extend([
        "",
        "S01 至 S03 的 z 载荷逐图逐字节相同。解冻超先验后，判断压缩效果需合计 y 和 z 的变化。",
        "",
        "## 区分额外训练与双模块贡献",
        "",
        f"S04 相对 S01 的实测 RD 差为 {pairs['S04 - S01']['delta']['rd']:+.8f}。"
        f"从 S01 仅微调熵模型（control）的差值为 {pairs['control - S01']['delta']['rd']:+.8f}。"
        f"在相同解冻计划下，S04 相对 control 的差值为 {pairs['S04 - control']['delta']['rd']:+.8f}。",
        "",
        "control 与 S04 共用数据、种子、训练轮数、共享参数学习率和选模规则。"
        "control 不含物理预测头、调制层或物理损失。S04 相对 control 的增量涵盖双模块、额外参数、"
        "S02 与 S03 的预训练以及辅助监督，无法单独归因于物理标签或两模块协同。",
        "",
        "## 留出集切片分析",
        "",
        "对 412 张留出图取 256×256 中心裁剪。各切片和 z 按似然估计 bpp，不含文件头。"
        "首切片没有已解码的 y 上下文，能直接观察超先验和字典检索共同变化的影响。",
        "",
        "| 模型 | y₁ | y₂ | y₃ | y₄ | y₅ | z | 估计 RD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    slices = result["slices"]
    for name, values in slices.items():
        row = [*values["y"], values["z"], values["loss"]]
        lines.append(f"| {name} | " + " | ".join(f"{v:.8f}" for v in row) + " |")
    lines.append("")
    for target, ref in (("control", "S01"), ("S04", "control")):
        a, b = slices[target], slices[ref]
        lines.append(
            f"- {target} − {ref} 的首切片变化 {a['y'][0] - b['y'][0]:+.8f} bpp，"
            f"其余四片合计 {sum(a['y'][1:]) - sum(b['y'][1:]):+.8f} bpp，"
            f"z 变化 {a['z'] - b['z']:+.8f} bpp。"
        )
    if {"off", "local", "global"} <= slices.keys():
        joint, off, local, water = (slices[k] for k in ("S04", "off", "local", "global"))
        lines.extend([
            "",
            "固定 S04 权重，off 关闭两路，local 仅开 Query 调制，global 仅开字典调制。"
            f"双开相对双关的首切片变化 {joint['y'][0] - off['y'][0]:+.8f} bpp，"
            f"估计 RD 变化 {joint['loss'] - off['loss']:+.8f}。"
            f"估计 RD 交互差（双开 − local − global + off）为 "
            f"{joint['loss'] - local['loss'] - water['loss'] + off['loss']:+.8f}。"
            "负值表示在这组固定权重上双开的 RD 降幅超过两路单开降幅之和。"
            "开关实验只衡量推理时对调制的依赖，关闭模块后未重训。",
        ])
    if "selection_by_epoch" in result:
        lines.extend([
            "", "## 相同训练步数下的留出集表现", "",
            "两组可以选中不同轮次。下表按相同轮次对齐，排除选模轮次差异。"
            "实际码流只评测各组最佳权重。", "",
            "| 轮次 | S04 估计 RD | control 估计 RD | S04 − control |",
            "| ---: | ---: | ---: | ---: |",
        ])
        for row in result["selection_by_epoch"]:
            lines.append(f"| {row['epoch']} | {row['joint']:.8f} | {row['control']:.8f} | "
                         f"{row['delta']:+.8f} |")
    return "\n".join(lines) + "\n"
