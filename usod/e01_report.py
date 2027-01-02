"""Audit E01 selections, then compare the four independent valid evaluations."""

import csv
import math

import numpy as np

from usod.compare import _bootstrap_ci95, _check_stream, _rows
from usod.records import read, write_json

CONTROL, TRI = "E01_control", "E01_tri_v1"
MODELS = ("S01", "S06_e14", CONTROL, TRI)
PAIRS = (
    (CONTROL, "S01"), (TRI, CONTROL), (TRI, "S01"),
    (CONTROL, "S06_e14"), (TRI, "S06_e14"), ("S06_e14", "S01"),
)
CHANNELS = ("psnr_r", "psnr_g", "psnr_b")
METRICS = ("bpp", "y_bpp", "z_bpp", "header_bpp", "psnr", *CHANNELS, "ms_ssim", "mse", "rd")
BOOTSTRAP = dict(seed=0, resamples=10_000, unit="matched image")


def _audit_selection(history, selected, cfg):
    if [r["epoch"] for r in history] != list(range(1, cfg["epochs"] + 1)):
        raise ValueError("Incomplete selection history")
    if any(r["selection"]["count"] != cfg["selection_count"]
           or not math.isfinite(r["selection"]["loss"]) for r in history):
        raise ValueError("Incomplete or invalid selection estimates")
    top = sorted(history, key=lambda r: (r["selection"]["loss"], r["epoch"]))[:3]
    actual = sorted(selected["candidates"], key=lambda c: (c["estimated_rd"], c["epoch"]))
    if (len(actual) != 3
            or [(c["epoch"], c["estimated_rd"], c["checkpoint_sha256"]) for c in actual] != [
                (r["epoch"], r["selection"]["loss"], r["checkpoint_sha256"]) for r in top]
            or not all(math.isfinite(c["rd"]) for c in actual)):
        raise ValueError("Real coding candidates disagree with selection Top-3")
    winner = min(actual, key=lambda c: (c["rd"], c["epoch"]))
    if (winner["epoch"], winner["checkpoint_sha256"]) != (selected["best_epoch"], selected["best_sha256"]):
        raise ValueError("Best checkpoint disagrees with real selection RD")
    return dict(selected, candidates=actual, rd_change_vs_estimated_winner=winner["rd"] - actual[0]["rd"])


def _valid_scores(folder, names, lmbda, digest):
    summary = read(folder / "metrics_summary.json")
    rows = _rows(folder)
    if (summary["bpp_type"] != "actual_file" or [r["image"] for r in rows] != names or summary["count"] != len(names)
            or summary["checkpoint_sha256"] != digest):
        raise ValueError(f"Unpaired valid rows or wrong checkpoint in {folder}")
    values = np.empty((len(rows), len(METRICS)))
    shapes = []
    for i, row in enumerate(rows):
        h, w = int(row["height"]), int(row["width"])
        shapes.append((h, w))
        size = dict(header=0, y=0, z=0, total=0)
        _check_stream(folder, row, size)
        scores = {k: float(row[k]) for k in METRICS if k != "header_bpp"}
        if any(not math.isfinite(v) and not (k in CHANNELS and v == math.inf) for k, v in scores.items()):
            raise ValueError(f"Non-finite score for {folder / row['image']}")
        scores["header_bpp"] = 8 * size["header"] / (h * w)
        for part, field in (("total", "bpp"), ("y", "y_bpp"), ("z", "z_bpp")):
            if not math.isclose(scores[field], 8 * size[part] / (h * w), rel_tol=1e-12):
                raise ValueError(f"Invalid {field} for {folder / row['image']}")
        mse = scores["mse"]
        channel_mean = sum(10 ** (-scores[k] / 10) for k in CHANNELS) / 3
        if (not math.isclose(mse, 10 ** (-scores["psnr"] / 10), rel_tol=1e-5)
                or not math.isclose(mse, channel_mean, rel_tol=1e-5)
                or not math.isclose(scores["rd"], scores["bpp"] + lmbda * 255 ** 2 * mse)):
            raise ValueError(f"Invalid distortion or RD for {folder / row['image']}")
        values[i] = [scores[k] for k in METRICS]
    means = {k: None if math.isinf(v) else v for k, v in zip(METRICS, values.mean(axis=0).tolist())}
    for key in METRICS:
        if key != "header_bpp" and means[key] is not None and not math.isclose(means[key], summary[key]):
            raise ValueError(f"Mean {key} disagrees with per-image scores in {folder}")
    return dict(means, checkpoint_sha256=digest), values, shapes


def _comparison(new, reference):
    # Exact reconstruction of a channel makes the mean channel PSNR infinite.
    # Omit that contrast rather than silently changing the sample of images.
    finite = np.isfinite(new).all(axis=0) & np.isfinite(reference).all(axis=0)
    keys = [k for k, ok in zip(METRICS, finite) if ok]
    differences = new[:, finite] - reference[:, finite]
    delta = dict(zip(keys, differences.mean(axis=0).tolist()))
    return dict(delta=delta, ci95=_bootstrap_ci95(differences, keys, BOOTSTRAP),
                rd_lower=int((differences[:, keys.index("rd")] < 0).sum()))


def generate(out, cfg):
    histories, selections = {}, {}
    for arm in (CONTROL, TRI):
        histories[arm] = read(out / arm / "history.json")
        selections[arm] = _audit_selection(histories[arm], read(out / arm / "selection.json"), cfg)
    for a, b in zip(histories[CONTROL], histories[TRI]):
        if (a["lr_sha256"] != b["lr_sha256"] or a["steps"] != b["steps"] or a["total_steps"] != b["total_steps"]
                or any(a[k][p] != b[k][p] for k in ("lr", "lr_end") for p in ("backbone", "aux"))):
            raise ValueError("Different backbone schedules or update counts")

    names = (out / "valid.txt").read_text(encoding="utf-8").splitlines()
    if len(set(names)) != len(names) or len(names) != cfg["valid_count"]:
        raise ValueError("Incomplete or duplicate valid manifest")
    digests = {"S01": cfg["checkpoint_sha256"], "S06_e14": cfg["s06_sha256"]}
    epochs = {"S01": 9, "S06_e14": 14}
    for arm, chosen in selections.items():
        digests[arm], epochs[arm] = chosen["best_sha256"], chosen["best_epoch"]
    summaries, scores, shapes = {}, {}, {}
    for name in MODELS:
        summary, scores[name], shapes[name] = _valid_scores(
            out / "valid" / name, names, cfg["lmbda"], digests[name])
        if shapes[name] != shapes["S01"]:
            raise ValueError(f"Different image sizes in {name}")
        summaries[name] = dict(summary, epoch=epochs[name])

    comparisons = {f"{a} - {b}": _comparison(scores[a], scores[b]) for a, b in PAIRS}
    result = dict(summaries=summaries, comparisons=comparisons, selection=selections,
                  count=len(names), lmbda=cfg["lmbda"], bootstrap=BOOTSTRAP)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["model", "epoch", *METRICS, "checkpoint_sha256"])
        writer.writeheader()
        for name, summary in summaries.items():
            writer.writerow(dict(model=name, **summary))
    with (out / "paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "reference", "metric", "mean_difference", "ci95_low", "ci95_high"])
        for a, b in PAIRS:
            pair = comparisons[f"{a} - {b}"]
            for metric, delta in pair["delta"].items():
                writer.writerow([a, b, metric, delta, *pair["ci95"][metric]])
    checks = out / "preflight.json"
    tmp = out / "results.md.tmp"
    tmp.write_text(_report(result, histories, cfg, read(checks) if checks.exists() else None), encoding="utf-8")
    tmp.replace(out / "results.md")
    write_json(out / "comparison.json", result)
    return result


def _finding(pair):
    lo, hi = pair["ci95"]["rd"]
    verdict = "区间支持 RD 降低" if hi < 0 else "区间支持 RD 升高" if lo > 0 else "区间含零，增减方向尚不确定"
    return (f"ΔRD 为 {pair['delta']['rd']:+.8f}，95% 区间为 [{lo:+.8f}, {hi:+.8f}]。"
            f"{verdict}。其中 {pair['rd_lower']:,} 张图的 RD 降低。")


def _report(result, histories, cfg, checks):
    pairs = result["comparisons"]
    protocol, modules = pairs[f"{CONTROL} - S01"], pairs[f"{TRI} - {CONTROL}"]
    total = pairs[f"{TRI} - S01"]["delta"]["rd"]
    delta = modules["delta"]
    control, tri = histories[CONTROL], histories[TRI]
    selection = result["selection"]
    count = result["count"]
    lines = [
        f"# E01 · USOD 全图压缩实验 · DCAE-MSE λ={result['lmbda']}", "",
        f"**三模块增量**　{TRI} 相对 {CONTROL} 的 {_finding(modules)}"
        "这项比较包含光谱注意力、Query 与字典 FiLM，以及共享物理头、蒸馏和新增参数的学习率安排。"
        "两组训练预算相同，但各自入选的轮次可能不同。无法据此单独归因到某个模块或证明三者存在协同效应。", "",
        f"三模块组相对对照的码率变化为 {delta['bpp']:+.8f} bpp，其中 y 变化 {delta['y_bpp']:+.8f}，"
        f"z 变化 {delta['z_bpp']:+.8f}。加权失真项变化 {delta['rd'] - delta['bpp']:+.8f}，"
        f"RGB PSNR 变化 {delta['psnr']:+.6f} dB，MS-SSIM 变化 {delta['ms_ssim']:+.8f}。", "",
        f"**训练协议与额外预算**　{CONTROL} 相对 S01 的 {_finding(protocol)}"
        "这项比较同时改变了续训步数、裁剪、学习率和选模流程，无法分离每一项的贡献。", "",
        f"{TRI} 相对 S01 的总 ΔRD 为 {total:+.8f}，可分解为协议及续训项 "
        f"{protocol['delta']['rd']:+.8f} 与三模块增量 {modules['delta']['rd']:+.8f}。"
        "S06_e14 使用不同的分阶段训练与初始化，仅作历史参照。", "",
        "## 独立验证集的真实码流", "",
        f"四组按同一份 valid.txt 对 {count:,} 张全图写入并读回 .bin，再独立解码。"
        "实际 bpp 由 y、z 两段载荷和 12 字节文件头组成，分母为原图像素数。去除补边，"
        "将重建值裁限在 [0, 1] 后截断到 8 位 RGB，按图计算指标再等权平均。"
        f"每张图的 RD = bpp + {result['lmbda']} × 255² × 归一化 RGB MSE，越低越好。"
        "PSNR 单位为 dB。", "",
        "| 模型 | 轮次 | 实际 bpp | y bpp | z bpp | 头 bpp | RGB PSNR | R | G | B | MS-SSIM | 实际 RD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in result["summaries"].items():
        psnr = " | ".join(f"{s[k]:.6f}" if s[k] is not None else "+∞" for k in ("psnr", *CHANNELS))
        lines.append(f"| {name} | {s['epoch']} | {s['bpp']:.8f} | {s['y_bpp']:.8f} | {s['z_bpp']:.8f} | "
                     f"{s['header_bpp']:.8f} | {psnr} | {s['ms_ssim']:.8f} | {s['rd']:.8f} |")
    lines.extend([
        "", "## 逐图配对差异", "",
        "Δ失真为 λ 加权后的失真项变化，和 Δbpp 相加等于 ΔRD。", "",
        "| 目标 − 参照 | Δbpp | Δy bpp | Δz bpp | Δ失真 | ΔRGB PSNR | ΔMS-SSIM | ΔRD [95% 区间] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair, stats in pairs.items():
        d, (lo, hi) = stats["delta"], stats["ci95"]["rd"]
        lines.append(f"| {pair} | {d['bpp']:+.8f} | {d['y_bpp']:+.8f} | {d['z_bpp']:+.8f} | "
                     f"{d['rd'] - d['bpp']:+.8f} | {d['psnr']:+.6f} | {d['ms_ssim']:+.8f} | "
                     f"{d['rd']:+.8f} [{lo:+.8f}, {hi:+.8f}] |")
    lines.extend([
        "", f"按同一图像的指标差有放回重采样 {BOOTSTRAP['resamples']:,} 次，每次抽 {count:,} 张，"
        f"种子为 {BOOTSTRAP['seed']}。区间取均值差的第 2.5 与 97.5 百分位。"
        "各指标的配对区间见 [paired.csv](paired.csv)。完全无误差的通道记为 +∞，该通道不求差。"
        "区间仅反映固定权重的图像抽样波动，未覆盖重训方差，也未校正多重比较。"
        "本实验只有一个随机种子和一个 λ，不能推算 BD-rate。", "",
        "## 全图选模与排序复核", "",
        f"每轮取 selection.txt 中全部 {cfg['selection_count']} 张图，居中补零至 128 的倍数，"
        "以 eval 模式离散量化。全图 y、z 负对数似然加文件头，按原图面积归一化。"
        "失真与实际评测使用相同的 8 位 RGB 口径。每组训练结束后只对估计 RD 最低的三轮"
        "在同一留出集做真实 rANS 编解码，按实测 RD 锁定 best.pth。锁定后才做 valid 评测。"
        "这项复核仅覆盖候选三轮，无法确定其他轮次的真实码流排名。", "",
        "| 模型 | 估计排名 | 轮次 | 估计 RD | 实际 RD | 实际 − 估计 | 实际 bpp | 入选 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for arm, choice in selection.items():
        for rank, c in enumerate(choice["candidates"], 1):
            mark = "是" if c["epoch"] == choice["best_epoch"] else ""
            lines.append(f"| {arm} | {rank} | {c['epoch']} | {c['estimated_rd']:.8f} | {c['rd']:.8f} | "
                         f"{c['rd'] - c['estimated_rd']:+.8f} | {c['bpp']:.8f} | {mark} |")
    lines.append("")
    for arm, choice in selection.items():
        first = choice["candidates"][0]["epoch"]
        lines.append(f"- {arm} 估计第一为第 {first} 轮，复核入选第 {choice['best_epoch']} 轮。"
                     f"与估计第一相比，入选权重的留出集实测 ΔRD 为 {choice['rd_change_vs_estimated_winner']:+.8f}。")
    h, w = cfg["crop"]
    lines.extend([
        "", "## 训练预算与逐轮记录", "",
        f"两组均从 S01 第 9 轮起步，使用同一份 train.txt，随机裁剪高 {h}、宽 {w}，"
        f"覆盖 640×480 图像面积的 {h*w/(640*480):.0%}。每个微批量为 {cfg['batch_size']} 张，"
        f"梯度累积 {cfg['grad_accum']} 次，有效批量为 {cfg['batch_size']*cfg['grad_accum']}，"
        f"每轮 {control[0]['steps']:,} 步，共 {control[-1]['total_steps']:,} 次主干更新。"
        f"两组均从第一步更新主干，前 {cfg['warmup_epochs']} 轮线性预热，随后按步余弦退火。"
        f"辅助 Adam 学习率为 {cfg['aux_learning_rate']:g}。主干及辅助参数的逐步学习率摘要逐轮一致。"
        f"训练各轮记录的 PyTorch 峰值分配显存分别为对照 {max(r['peak_gib'] for r in control):.2f} GiB、"
        f"三模块 {max(r['peak_gib'] for r in tri):.2f} GiB，不含 CUDA 上下文。", "",
        "对照使用原版 DCAE。实验组新增模块与主干同步更新，局部距离图与 RGB 共用裁剪框，"
        f"水体向量沿用 S02 全图缓存，四项伪标签 MSE 的均值权重为 {cfg['physics_weight']:g}。"
        "物理头读取分离梯度后的超先验特征，蒸馏损失不回传到超先验编解码器。"
        "要量化隔离本身的收益，还需同预算、仅改变梯度隔离的对照。", "",
    ])
    if checks:
        teacher = checks["tri"]["teacher"]
        lines.extend([
            f"[GPU 预检](preflight.json) 单独对伪标签损失求导。该样本加权损失为 {teacher['weighted_loss']:.8f}，"
            f"物理头的梯度范数为 {teacher['head_norm']:.6g}，物理头之外接收该梯度的参数张量有 "
            f"{teacher['non_head_connected']} 个。两组都在临时更新后重新加载独立模型，"
            "核验重复编码字节和解码重建的逐位一致性。临时更新不计入正式训练。", "",
        ])
    lines.extend([
        "| 轮次 | 主干首步 → 末步 | 新模块首步 → 末步 | 对照估计 RD | 三模块估计 RD | 三模块 − 对照 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for a, b in zip(control, tri):
        x, y = a["selection"]["loss"], b["selection"]["loss"]
        lines.append(f"| {a['epoch']} | {a['lr']['backbone']:.4g} → {a['lr_end']['backbone']:.4g} | "
                     f"{b['lr']['modules']:.4g} → {b['lr_end']['modules']:.4g} | "
                     f"{x:.8f} | {y:.8f} | {y - x:+.8f} |")
    lines.extend([
        "", "详见 [配置](config.json)、[对照历史](E01_control/history.json)、"
        "[三模块历史](E01_tri_v1/history.json)、[汇总](summary.csv) 和 [配对统计](comparison.json)。",
    ])
    return "\n".join(lines) + "\n"
