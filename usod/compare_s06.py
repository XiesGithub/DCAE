"""Compare saved USOD streams and PNGs. This module never loads a model."""

import csv
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageChops

from usod.compare import METRICS, _bootstrap_ci95, _check_stream, _rows


ROUTES = {
    "official": "000", "S01": "000", "S02": "010", "S03": "001", "S04_control": "000",
    "S04": "011", "S05": "100", "S06_control": "011", "S06": "111",
}
MODELS = tuple(ROUTES)
PAIRS = (
    ("S01", "official"), ("S02", "S01"), ("S03", "S01"), ("S04_control", "S01"),
    ("S04", "S01"), ("S04", "S02"), ("S04", "S03"), ("S04", "S04_control"),
    ("S05", "S01"), ("S06_control", "S04"),
    ("S06", "S06_control"), ("S06", "S04"), ("S06", "S05"), ("S06", "S01"), ("S06", "official"),
)
PAIRED = (*METRICS, "rd", "y_bpp", "z_bpp")
CHANNELS = ("psnr_r", "psnr_g", "psnr_b")
SCORES = (*PAIRED, "header_bpp", *CHANNELS)
SQUARES = np.arange(256, dtype=np.int64) ** 2


def _parameters(folder, summary):
    if "parameters" in summary:
        return summary["parameters"]
    # Both S04 arms wrote strict checkpoint loading statistics to S04/run.log.
    run = folder.parent
    log = (run.parent if run.name == "control" else run) / "run.log"
    if log.exists():
        pattern = rf"^Strict load {re.escape(summary['checkpoint'])}, .*parameters=(\d+)$"
        matches = set(re.findall(pattern, log.read_text(encoding="utf-8"), re.MULTILINE))
        if len(matches) == 1:
            return int(matches.pop())
    return None


def _image(path, records, folders, lmbda):
    """Read the source once. Complement historical CSVs from their original output artifacts."""
    with Image.open(path) as image:
        src = image.convert("RGB")
    pixels = src.width * src.height
    scores, sizes, frozen_z = {}, {}, {}
    for name, row in records.items():
        folder = folders[name]
        if row["image"] != path.name or (int(row["width"]), int(row["height"])) != src.size:
            raise ValueError(f"Unpaired record for {name} and {path}")
        sizes[name] = size = dict(header=0, y=0, z=0, total=0)
        z = _check_stream(folder, row, size)
        if name in ("S01", "S02", "S03"):
            frozen_z[name] = z
        bpp, psnr, ms_ssim = (float(row[k]) for k in METRICS)
        if bpp != 8 * size["total"] / pixels:
            raise ValueError(f"Invalid bpp for {name} and {path}")
        with Image.open(folder / "reconstructed_images" / path.name) as rec:
            if rec.size != src.size:
                raise ValueError(f"Reconstruction size mismatch for {name} and {path}")
            hist = ImageChops.difference(src, rec.convert("RGB")).histogram()
        mse = np.asarray(hist).reshape(3, 256) @ SQUARES / pixels
        if not np.isclose(mse.mean(), 255**2 * 10 ** (-psnr / 10), rtol=1e-5, atol=0):
            raise ValueError(f"Saved RGB PSNR disagrees with reconstruction for {name} and {path}")
        with np.errstate(divide="ignore"):
            channels = 10 * np.log10(255**2 / mse)
        rd = bpp + lmbda * 255**2 * 10 ** (-psnr / 10)
        rates = [8 * size[k] / pixels for k in ("y", "z", "header")]
        scores[name] = [bpp, psnr, ms_ssim, rd, *rates, *channels]
    if len(set(frozen_z.values())) > 1:
        raise ValueError(f"Unexpected z change across S01–S03 for {path}")
    return scores, sizes


def _compare(new, old, bootstrap):
    diff = new[:, :len(PAIRED)] - old[:, :len(PAIRED)]
    delta = dict(zip(PAIRED, diff.mean(axis=0).tolist()))
    return dict(
        delta=delta, ci95=_bootstrap_ci95(diff, PAIRED, bootstrap),
        bpp_change_percent=100 * delta["bpp"] / old[:, 0].mean().item(),
        rd_lower=int((diff[:, PAIRED.index("rd")] < 0).sum()),
    )


def compare_s06(cfg, out, groups, folders, summaries, best, *, switches, profile):
    paths = groups["valid"]
    rows, scores, sizes = {}, {}, {}
    for name in MODELS:
        summary = summaries[name]
        rows[name] = _rows(folders[name])
        if (summary["bpp_type"] != "actual_file" or summary["successful"] != len(paths)
                or len(rows[name]) != len(paths) or len(paths) != cfg["valid_count"]):
            raise ValueError(f"Incomplete actual-file evaluation for {name}")
        scores[name] = np.empty((len(paths), len(SCORES)))
        sizes[name] = dict(header=0, y=0, z=0, total=0)

    def collect(i):
        return _image(paths[i], {k: rows[k][i] for k in MODELS}, folders, cfg["lmbda"])

    with ThreadPoolExecutor(max_workers=max(1, cfg["workers"])) as pool:
        for i, (values, counts) in enumerate(pool.map(collect, range(len(paths)))):
            for name in MODELS:
                scores[name][i] = values[name]
                for k, size in counts[name].items():
                    sizes[name][k] += size
            if (i + 1) % 250 == 0:
                print(f"S06 saved stream and RGB statistics {i + 1}/{len(paths)}")

    measured = {}
    for name, values in scores.items():
        s = summaries[name]
        means = dict(zip(SCORES, values.mean(axis=0).tolist()))
        if not np.allclose([means[k] for k in METRICS], [s[k] for k in METRICS], rtol=0, atol=1e-12):
            raise ValueError(f"Per-image metrics disagree with {name} summary")
        for k in CHANNELS:
            if np.isposinf(means[k]):
                means[k] = None  # Exact channel reconstruction on at least one image.
        measured[name] = {**means, **s, "parameters": _parameters(folders[name], s),
                          "forward_gmac": profile["modes"][ROUTES[name]]["macs"] / 1e9,
                          "pipeline_ms": s["elapsed_seconds"] * 1000 / len(paths)}

    bootstrap = dict(seed=0, resamples=10_000, unit="image pair")
    comparisons = {f"{a} - {b}": _compare(scores[a], scores[b], bootstrap) for a, b in PAIRS}
    result = dict(summaries=measured, bytes=sizes, comparisons=comparisons, bootstrap=bootstrap,
                  best=best, switches=switches, lmbda=cfg["lmbda"], selection_count=cfg["selection_count"],
                  crop=cfg["crop"], select_from=cfg["select_from"],
                  padded_hw=profile["modes"]["111"]["padded_hw"], profile_image=profile["image"])
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        keys = ("model", *SCORES, "successful", "parameters", "forward_gmac", "gpu", "elapsed_seconds",
                "pipeline_ms", "encode_ms", "decode_ms", "checkpoint", "checkpoint_sha256")
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        for name, s in measured.items():
            writer.writerow(dict(s, model=name))
    with (out / "paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "model", *SCORES])
        for i, path in enumerate(paths):
            for name in MODELS:
                writer.writerow([path.name, name, *scores[name][i]])
    (out / "results.md").write_text(_report(result), encoding="utf-8")
    return result


def _switch_table(result):
    switches = result["switches"]
    loss = {k: s["loss"] for k, s in switches.items()}
    lines = [
        "## 固定 S06 最佳权重的开关消融", "",
        f"在训练集留出的 {result['selection_count']} 张图上取 {result['crop']}×{result['crop']} 中心裁剪。"
        "从左到右三位依次表示光谱注意力、Query 调制、字典调制，1 为开启。"
        "y 和 z 按似然估计，未计文件头。关闭模块时保留已联合微调的其余权重。",
        "", "| 开关 | y 估计 bpp | z 估计 bpp | 估计 RD |", "| --- | ---: | ---: | ---: |",
    ]
    for k, s in sorted(switches.items()):
        lines.append(f"| {k} | {sum(s['y']):.8f} | {s['z']:.8f} | {s['loss']:.8f} |")
    lines.extend(["", "| 模块 | 单开 − 全关 RD | 全开 − 仅关闭该模块 RD |", "| --- | ---: | ---: |"])
    for name, on, off in (("光谱", "100", "011"), ("Query", "010", "101"), ("字典", "001", "110")):
        lines.append(f"| {name} | {loss[on] - loss['000']:+.8f} | {loss['111'] - loss[off]:+.8f} |")
    interaction = loss["111"] - loss["011"] - loss["100"] + loss["000"]
    trend = "更低" if interaction < 0 else "更高" if interaction > 0 else "相同"
    qd_on = loss["111"] - loss["110"] - loss["101"] + loss["100"]
    qd_off = loss["011"] - loss["010"] - loss["001"] + loss["000"]
    lines.extend([
        "", f"光谱注意力与双路调制的交互差 RD(111) − RD(011) − RD(100) + RD(000) 为 {interaction:+.8f}。"
        f"与双路关闭相比，双路开启时加入光谱注意力的 RD 增量{trend}。"
        f"按相同公式，光谱关闭和开启时 Query 与字典两路的交互差分别为 {qd_off:+.8f} 和 {qd_on:+.8f}，"
        f"相减得到三阶交互差 {qd_on - qd_off:+.8f}。"
        "这些差异描述固定模型在留出集上的推理依赖，无法推出各开关组合分别重训后的协同收益。",
    ])
    return lines


def _report(result):
    summaries, pairs, best = (result[k] for k in ("summaries", "comparisons", "best"))
    matched = pairs["S06 - S06_control"]
    lo, hi = matched["ci95"]["rd"]
    trend = "降低" if hi < 0 else "升高" if lo > 0 else "变化方向尚不确定"
    delta = matched["delta"]
    dist = delta["rd"] - delta["bpp"]
    main, control = summaries["S06"], summaries["S06_control"]
    channels = ""
    if all(main[k] is not None and control[k] is not None for k in CHANNELS):
        changes = "、".join(f"{main[k] - control[k]:+.6f}" for k in CHANNELS)
        channels = f"R、G、B 通道的 PSNR 变化依次为 {changes} dB。"
    lines = [
        f"# USOD 水下压缩联合微调 · DCAE-MSE λ={result['lmbda']}", "",
        f"从第 {result['select_from']} 轮起，按留出集最低估计 RD 选模。S06 与 S06_control 分别选中"
        f"第 {best['S06']['epoch']}、{best['S06_control']['epoch']} 轮。"
        f"相对等步数对照，S06 的平均实际 RD {trend}，"
        f"差值 {matched['delta']['rd']:+.8f}，95% 区间 [{lo:+.8f}, {hi:+.8f}]。"
        f"{main['successful']:,} 张验证图中有 {matched['rd_lower']:,} 张 RD 降低。",
        "",
        f"其中实际码率变化 {delta['bpp']:+.8f} bpp，λ 加权失真项变化 {dist:+.8f}。"
        f"整体 PSNR 变化 {delta['psnr']:+.6f} dB，MS-SSIM 变化 {delta['ms_ssim']:+.8f}。{channels}",
        "", "## 独立验证集全图实测", "",
        "official 为官方预训练。官方和 S01 至 S05 沿用已存逐图评测，含 S04 的无物理调制对照。"
        "逐个读取已保存的码流长度字段，并用原图与 8 位 RGB 重建 PNG 计算分通道 PSNR、核对整体 PSNR。"
        "各项指标均逐图等权平均。实际 bpp 为含 12 字节头的文件总比特数除以原图像素数。"
        f"各图 RD = bpp + {result['lmbda']} × 255² × 10^(−RGB PSNR/10)，越低越好。",
        "", "| 模型 | 实际 bpp | y bpp | z bpp | 头 bpp | RGB PSNR | R | G | B | MS-SSIM | RD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in summaries.items():
        psnrs = " | ".join(f"{s[k]:.6f}" if s[k] is not None else "+∞" for k in ("psnr", *CHANNELS))
        lines.append(f"| {name} | {s['bpp']:.8f} | {s['y_bpp']:.8f} | {s['z_bpp']:.8f} | "
                     f"{s['header_bpp']:.8f} | {psnrs} | {s['ms_ssim']:.8f} | {s['rd']:.8f} |")
    lines.extend([
        "", "PSNR 单位为 dB。分通道若有完全无误差的图像，该通道均值为 +∞，汇总 CSV 留空。",
        "", "## 配对差异与贡献", "",
        "| 目标 − 参照 | Δbpp (%) | Δy bpp | Δz bpp | ΔPSNR (dB) | ΔMS-SSIM | ΔRD [95% 区间] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair, stats in pairs.items():
        d, (lo, hi) = stats["delta"], stats["ci95"]["rd"]
        lines.append(f"| {pair} | {stats['bpp_change_percent']:+.4f} | {d['y_bpp']:+.8f} | "
                     f"{d['z_bpp']:+.8f} | {d['psnr']:+.6f} | {d['ms_ssim']:+.8f} | "
                     f"{d['rd']:+.8f} [{lo:+.8f}, {hi:+.8f}] |")
    lines.extend([
        "", "对每对模型按图像配对重采样 10,000 次（种子 0），取均值差的 95% 百分位区间。"
        "区间反映固定权重下的图像抽样波动，未涵盖重训方差或校正多重比较。", "",
        "- S02 和 S03 相对 S01 分别加入局部 Query 和全局字典调制，均包含物理预测头及其监督。"
        "三者的 z 载荷逐图逐字节一致，码率差来自 y。"
        f"两种单路方案的 RD 差依次为 {pairs['S02 - S01']['delta']['rd']:+.8f} 和 "
        f"{pairs['S03 - S01']['delta']['rd']:+.8f}。",
        "- S04_control 相对 S01 衡量额外熵模型训练的影响。S04 相对 S04_control 包含两路调制、"
        f"各自预训练及物理监督，RD 差为 {pairs['S04 - S04_control']['delta']['rd']:+.8f}。"
        "无法仅凭 S02、S03、S04 的差值判断互补性。",
        f"- S05 相对 S01 的 RD 差为 {pairs['S05 - S01']['delta']['rd']:+.8f}，"
        "包含编码端光谱方案及额外训练的影响。",
        "- S06_control 从 S04 继续对齐与全模型微调。S06 相对 S04 同时包含额外训练和编码器补丁。"
        "与 S06_control 的差异反映引入 S05 编码器补丁后联合微调的增量，"
        "涵盖光谱门控和补丁中的浅层改动。两组训练预算一致，选模轮次可不同。",
        "", "## 复杂度与真实编解码耗时", "",
        "| 模型 | 参数量 | 前向 GMAC | GPU | 评测总秒数 | 全流程 ms/图 | 编码 ms/图 | 解码 ms/图 |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for name, s in summaries.items():
        params = f"{s['parameters']:,}" if s["parameters"] is not None else "—"
        times = " | ".join(f"{s[k]:.3f}" if k in s else "—" for k in ("pipeline_ms", "encode_ms", "decode_ms"))
        lines.append(f"| {name} | {params} | {s['forward_gmac']:.6f} | {s['gpu']} | "
                     f"{s['elapsed_seconds']:.2f} | {times} |")
    lines.extend([
        "", "参数量取自模型严格加载日志或评测记录。"
        f"GMAC 来自合入检查时同一图像 {result['profile_image']}（补边后高宽 "
        f"{result['padded_hw'][0]}×{result['padded_hw'][1]}）的对应开关路径。"
        "统计单次前向的卷积、转置卷积、线性层、注意力及光谱矩阵乘加。"
        "未计逐元素运算、熵概率计算和实际熵编解码。历史组按相同结构映射，未运行其权重。",
        "", "全流程均时由实际评测总耗时除以图数得到，"
        "包括图像及码流读写、编解码和指标计算。历史记录缺少分段计时，以 — 标出。"
        "S06 两组分别在 compress、decompress 前后同步 CUDA 并计时，包含 CPU 熵编码或解码及首图。"
        "各次评测的服务器负载不同，耗时差不能直接归因于模块。",
    ])
    if result["switches"] is not None:
        lines.extend(["", *_switch_table(result)])
    lines.extend([
        "", "## 后续验证", "",
        "1. 单个 λ 的实际码率变化无法替代等质量 BD-rate。可用已有 MSE 权重扩展到 "
        "λ=0.0018、0.0035、0.013、0.025、0.05，逐点匹配训练预算并复测真实码流，"
        "在共同质量区间报告 PSNR 和 MS-SSIM 曲线及 BD-rate。",
        "2. 按拍摄序列和水域去重划分，固定模型在 UIEB、LSUI 等未参与训练的水下原图上测试，"
        "按色偏、照度和浑浊程度分组。用原始输入作为压缩重建目标，并加入自然图像测试域外退化。",
        "3. 采用多个随机种子和相同训练预算独立重训开关组合。若需比较延迟，在相同空闲设备、"
        "分辨率、预热和同步条件下另做计时。",
        "", "详见 [summary.csv](summary.csv)、[paired.csv](paired.csv) 和 [comparison.json](comparison.json)。",
    ])
    return "\n".join(lines) + "\n"
