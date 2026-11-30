"""Homework 1：从 JSON 配置或 CSV prompt 读取十条内容，生成图片并评估 GPU 成本。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 本地运行时从课程源码目录导入；容器里 common.py 和 models.py 与本文件同目录。
_CODE_DIR = Path(__file__).resolve().parent
if not (_CODE_DIR / "common.py").is_file():
    # 从当前文件向上查找仓库根目录，不依赖 Homework 文件夹必须放在哪一层。
    _CODE_DIR = next(
        (
            parent / "01-consistent-media-generation-on-serverless-gpus" / "code"
            for parent in Path(__file__).resolve().parents
            if (
                parent
                / "01-consistent-media-generation-on-serverless-gpus"
                / "code"
                / "common.py"
            ).is_file()
        ),
        None,
    )
    if _CODE_DIR is None:
        raise FileNotFoundError("Cannot locate the course code directory containing common.py.")
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from common import asset_record, calculate_cost, load_pipeline, write_json  # noqa: E402
from models import SANA, ImageSpec  # noqa: E402


def _utc_now() -> str:
    """生成带时区的 UTC 时间，方便把容器内时间与 Job 记录对照。"""
    return datetime.now(timezone.utc).isoformat()


def _load_csv_config(path: Path) -> dict[str, Any]:
    """从 CSV 读取十条 prompt，并补上原 JSON 配置中的固定作业设置。"""
    prompts: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not {"id", "prompt"}.issubset(reader.fieldnames):
            raise ValueError("CSV 必须包含 id 和 prompt 两列。")
        for row_number, row in enumerate(reader, start=2):
            prompt_id = row.get("id")
            prompt = row.get("prompt")
            if prompt_id is None or prompt is None:
                raise ValueError(f"CSV 第 {row_number} 行缺少 id 或 prompt。")
            prompts.append({"id": prompt_id.strip(), "prompt": prompt.strip()})

    return {
        "schema_version": 1,
        "idea": (
            "A storybook portrait collection set in a charming European-inspired small town, "
            "following ten residents with distinct jobs, personalities, and magical roles."
        ),
        "why_this_idea": (
            "I chose this idea to bring everyday town life, royalty, and gentle fantasy together "
            "in one shared world. The contrasting characters make a varied collection while the "
            "architecture and illustration style keep it visually cohesive."
        ),
        "modality": "image",
        "model": SANA.model,
        "run": {
            "run_id": "homework1-sana-001",
            "method": "Job",
            "region": "eu-north1",
            "platform": "gpu-h100-sxm",
            "preset": "1gpu-16vcpu-200gb",
            "billing": "preemptible",
        },
        "generation": {
            "width": 512,
            "height": 512,
            "num_inference_steps": 20,
            "guidance_scale": 4.5,
            "negative_prompt": "text, letters, watermark, logo, blurry, low quality",
            "seed": 2026,
        },
        "prompts": prompts,
    }


def _load_config(path: Path) -> dict[str, Any]:
    """读取 CSV prompt 或兼容旧版 JSON，并检查作业必需字段。"""
    if path.suffix.lower() == ".csv":
        config = _load_csv_config(path)
    else:
        config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("配置文件最外层必须是 JSON object。")
    if config.get("schema_version") != 1:
        raise ValueError("schema_version 必须是 1。")

    idea = config.get("idea")
    if not isinstance(idea, str) or not idea.strip():
        raise ValueError("idea 必须是非空字符串。")
    reason = config.get("why_this_idea")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("why_this_idea 必须是非空字符串，用来回答作业的选题理由。")
    if config.get("modality") != "image":
        raise ValueError("当前 Homework 1 worker 只支持 Sana 图片生成，modality 必须为 image。")
    if config.get("model") != SANA.model:
        raise ValueError(f"当前 worker 固定使用 {SANA.model}，不能只通过 JSON 切换模型。")

    prompts = config.get("prompts")
    if not isinstance(prompts, list) or len(prompts) != 10:
        raise ValueError("Homework 1 要求 prompts 恰好包含 10 条记录。")
    prompt_ids: set[str] = set()
    for index, item in enumerate(prompts, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"prompts 第 {index} 条必须是 JSON object。")
        prompt_id = item.get("id")
        prompt = item.get("prompt")
        if not isinstance(prompt_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,49}", prompt_id
        ):
            raise ValueError(f"prompts 第 {index} 条的 id 格式无效。")
        if prompt_id in prompt_ids:
            raise ValueError(f"prompt id 重复：{prompt_id}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"prompts 第 {index} 条缺少非空 prompt。")
        if "seed" in item and (
            isinstance(item["seed"], bool) or not isinstance(item["seed"], int)
        ):
            raise ValueError(f"prompts 第 {index} 条的 seed 必须是整数。")
        prompt_ids.add(prompt_id)

    generation = config.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("generation 必须是 JSON object。")
    allowed_generation_keys = {
        "width",
        "height",
        "num_inference_steps",
        "guidance_scale",
        "negative_prompt",
        "seed",
    }
    unknown_generation_keys = set(generation) - allowed_generation_keys
    if unknown_generation_keys:
        raise ValueError(
            f"generation 中有不认识的设置：{', '.join(sorted(unknown_generation_keys))}"
        )
    # 用课程中的模型规格验证尺寸、步数、seed 等参数，并保留固定的 Sana 模型版本。
    spec_values = SANA.model_dump()
    spec_values.update(generation)
    spec = ImageSpec.model_validate(spec_values)
    if spec.width < 64 or spec.height < 64:
        raise ValueError("图片宽和高必须至少为 64 像素。")
    if spec.num_inference_steps < 1:
        raise ValueError("num_inference_steps 必须大于 0。")
    if not math.isfinite(spec.guidance_scale) or spec.guidance_scale < 0:
        raise ValueError("guidance_scale 必须是有限的非负数。")

    run = config.get("run")
    if not isinstance(run, dict):
        raise ValueError("run 必须是 JSON object。")
    if "run_id" in run:
        if not isinstance(run["run_id"], str):
            raise ValueError("run.run_id 必须是字符串。")
        _safe_run_id(run["run_id"])
    return config


def _safe_run_id(run_id: str) -> str:
    """仅接受安全的目录名字符，避免配置值意外写到输出目录之外。"""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", run_id):
        raise ValueError("run_id 只能包含字母、数字、点、下划线和连字符，且不能以符号开头。")
    return run_id


def run_generation(config_path: Path, output_dir: Path, run_id: str) -> Path:
    """只加载一次 Sana，按输入顺序生成十张图片并保存逐张耗时和可复现信息。"""
    import torch

    config = _load_config(config_path)
    run_id = _safe_run_id(run_id)
    generation = config["generation"]
    spec_values = SANA.model_dump()
    spec_values.update(generation)
    spec = ImageSpec.model_validate(spec_values)

    # 目录必须是新的，避免重复 Job 不小心覆盖已经生成的结果。
    output_dir.mkdir(parents=True, exist_ok=False)
    assets_dir = output_dir / "images"
    assets_dir.mkdir()
    config_copy = output_dir / "config_used.json"
    config_copy.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # metrics 先写入运行状态；即使生成过程中失败，finally 也会留下已完成部分的记录。
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "run_id": run_id,
        "idea": config["idea"],
        "why_this_idea": config["why_this_idea"],
        "modality": config["modality"],
        "model": spec.model,
        "model_revision": spec.model_revision,
        "generation": spec.model_dump(),
        "job": config["run"],
        "container_started_at": _utc_now(),
        "model_load_s": None,
        "generation_median_s": None,
        "runtime_s": None,
        "gpu_name": None,
        "assets": [],
    }
    metrics_path = output_dir / "metrics.json"
    run_started = time.perf_counter()
    write_json(metrics_path, metrics)

    try:
        # 这一次加载包含从 Hugging Face 下载缺失权重、初始化 Sana 并将其放上 GPU。
        load_started = time.perf_counter()
        pipe = load_pipeline(spec)
        metrics["model_load_s"] = round(time.perf_counter() - load_started, 3)
        metrics["gpu_name"] = torch.cuda.get_device_name(0)

        # 一次只生成一条 prompt；模型保持加载状态，避免十次重复启动模型。
        for index, item in enumerate(config["prompts"]):
            seed = int(item.get("seed", spec.seed + index))
            generator = torch.Generator(device="cuda").manual_seed(seed)
            torch.cuda.synchronize()
            generation_started = time.perf_counter()
            image = pipe(
                prompt=item["prompt"],
                **spec.params,
                generator=generator,
            ).images[0]
            torch.cuda.synchronize()
            generation_s = round(time.perf_counter() - generation_started, 3)

            # 每张图单独存档，记录 prompt、seed、文件大小和哈希以便检查与复现。
            image_path = assets_dir / f"{item['id']}.png"
            image.save(image_path, format="PNG")
            asset = {
                "id": item["id"],
                "prompt": item["prompt"],
                "seed": seed,
                "generation_s": generation_s,
                **asset_record(image_path),
            }
            metrics["assets"].append(asset)
            write_json(metrics_path, metrics)
            print(
                f"[{index + 1}/10] {item['id']}: "
                f"{generation_s:.3f}s -> {image_path}",
                flush=True,
            )

        # 中位数能降低首张预热等偶然慢样本对单张典型耗时的影响。
        metrics["generation_median_s"] = round(
            statistics.median(asset["generation_s"] for asset in metrics["assets"]),
            3,
        )
        metrics["status"] = "completed"
    finally:
        # 成功或失败都会记录最终容器状态；异常不会被吞掉，Job 仍会明确失败。
        metrics["finished_at"] = _utc_now()
        metrics["runtime_s"] = round(time.perf_counter() - run_started, 3)
        if metrics["status"] == "running":
            metrics["status"] = "incomplete"
        write_json(metrics_path, metrics)

    return metrics_path


def _report_rows(
    metrics: dict[str, Any],
    startup_s: float,
    gpu_hourly_usd: float,
    api_price_usd: float | None,
    idle_s: float,
) -> list[dict[str, str]]:
    """把作业答案和成本公式整理成适合表格查看的 key/value CSV 行。"""
    assets = metrics.get("assets")
    if metrics.get("status") != "completed" or not isinstance(assets, list) or len(assets) != 10:
        raise ValueError("只接受成功完成且包含 10 张图片的 metrics.json。")
    job = metrics.get("job")
    if not isinstance(job, dict):
        raise ValueError("metrics.json 缺少 Job 配置信息。")

    latencies = [float(asset["generation_s"]) for asset in assets]
    model_load_s = float(metrics["model_load_s"])
    median_s = statistics.median(latencies)
    costs = calculate_cost(
        startup_s=startup_s,
        ready_s=model_load_s,
        latency_s=latencies,
        price_per_hour=gpu_hourly_usd,
        counts=(1, 10, 100, 1000),
        idle_s=idle_s,
        api_price=api_price_usd,
    )

    # 先按作业的英文原题组织答案，再追加英文运行细节和成本拆分。
    rows = [
        (
            "What is the creative idea behind your asset? Why did you choose this topic? Two or three sentences.",
            f"{metrics['idea']} {metrics['why_this_idea']}",
            "text",
            "",
        ),
        ("Which model did you use?", metrics["model"], "model ID", ""),
        ("Which modality?", metrics["modality"], "type", ""),
        ("How did you run it?", job.get("method", "Job"), "type", ""),
        ("Which GPU did you run on?", metrics.get("gpu_name") or "unknown", "device", ""),
        (
            "What was your median generation time per media asset, in seconds?",
            f"{median_s:.3f}",
            "seconds/image",
            "Median of the 10 measured image-generation times.",
        ),
        (
            "What is your projected cost per asset at N = 1000, in USD?",
            f"{costs['projected_compute_usd_per_asset']['1000']:.6f}",
            "USD/image",
            "Fixed run cost / 1000 + median marginal GPU cost per image.",
        ),
        ("Region", str(job.get("region", "unknown")), "region", "Nebius Job region."),
        ("GPU platform", str(job.get("platform", "unknown")), "platform", "Nebius GPU platform."),
        ("VM preset", str(job.get("preset", "unknown")), "preset", "Nebius VM preset."),
        ("Billing type", str(job.get("billing", "unknown")), "type", "Job billing type."),
        ("Asset count", str(len(assets)), "images", "Images generated in this Job."),
        (
            "Measured startup time",
            f"{startup_s:.3f}",
            "seconds",
            "Time from Job submission to container start, supplied to the report command.",
        ),
        (
            "Model load time",
            f"{model_load_s:.3f}",
            "seconds",
            "One model load, including downloading missing weights or reading cached weights.",
        ),
        (
            "GPU hourly price",
            f"{gpu_hourly_usd:.6f}",
            "USD/hour",
            "Actual or effective average GPU price supplied to the report command.",
        ),
        (
            "Fixed run cost",
            f"{costs['fixed_run_usd']:.6f}",
            "USD/run",
            "GPU cost for startup, model loading, and configured idle time.",
        ),
        (
            "Marginal cost per image",
            f"{costs['marginal_compute_usd']:.6f}",
            "USD/image",
            "GPU hourly price multiplied by median image-generation time.",
        ),
        (
            "Projected cost per image at N = 10",
            f"{costs['projected_compute_usd_per_asset']['10']:.6f}",
            "USD/image",
            "Fixed run cost / 10 + median marginal GPU cost per image.",
        ),
        (
            "Projected total GPU compute cost at N = 1000",
            f"{costs['fixed_run_usd'] + costs['marginal_compute_usd'] * 1000:.6f}",
            "USD/run",
            "Projected GPU compute cost for one run generating 1000 images.",
        ),
        (
            "Cost scope",
            "GPU compute only; excludes disk, network, retries, and other charges",
            "note",
            "Spot prices can change; check Billing > Usage for the final charges.",
        ),
    ]
    if api_price_usd is not None:
        rows.extend(
            [
                (
                    "API price per image",
                    f"{api_price_usd:.6f}",
                    "USD/image",
                    "Optional comparison price for an external API.",
                ),
                (
                    "API breakeven batch size",
                    str(costs["breakeven_assets"]),
                    "images/run",
                    "Optional: batch size where projected self-hosting cost first matches the API; 0 means marginal GPU cost already exceeds the API price.",
                ),
            ]
        )
    rows.extend(
        (
            f"Generation time for asset {asset['id']}",
            f"{asset['generation_s']:.3f}",
            "seconds/image",
            "Measured image-generation time for this prompt.",
        )
        for asset in assets
    )
    return [
        {"question": question, "answer": answer, "unit": unit, "notes": notes}
        for question, answer, unit, notes in rows
    ]


def write_cost_report(
    metrics_path: Path,
    output_path: Path,
    startup_s: float,
    gpu_hourly_usd: float,
    api_price_usd: float | None,
    idle_s: float,
) -> Path:
    """读取成功的 metrics.json，按实测时间和传入价格生成 Homework 1 成本 CSV。"""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError("metrics.json 最外层必须是 JSON object。")
    rows = _report_rows(metrics, startup_s, gpu_hourly_usd, api_price_usd, idle_s)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("question", "answer", "unit", "notes"))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _build_parser() -> argparse.ArgumentParser:
    """定义容器生成与本地事后核算两种命令，避免把账单参数混进 GPU worker。"""
    parser = argparse.ArgumentParser(description="Homework 1 Sana 图片生成和事后成本报告")
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="在 GPU Job 中生成十张图片")
    run_parser.add_argument(
        "--config",
        "--input-csv",
        dest="config",
        type=Path,
        required=True,
        help="bucket 上的 homework1.csv（需含 id、prompt 列）；也兼容旧版 JSON 配置",
    )
    run_parser.add_argument("--output-dir", type=Path, help="输出目录，默认写到 /data/homework1/<run-id>")
    run_parser.add_argument("--run-id", help="本次运行 ID；默认读取配置中的 run_id")

    report_parser = commands.add_parser("report", help="Job 完成后生成实际成本 CSV")
    report_parser.add_argument("--metrics", type=Path, required=True, help="下载的 metrics.json")
    report_parser.add_argument("--output", type=Path, required=True, help="成本 CSV 的保存路径")
    report_parser.add_argument(
        "--startup-seconds",
        type=float,
        required=True,
        help="从提交 Job 到容器启动的实测秒数",
    )
    report_parser.add_argument(
        "--gpu-hourly-usd",
        type=float,
        required=True,
        help="本次运行实际或有效平均 GPU 美元/小时价格",
    )
    report_parser.add_argument(
        "--api-price-usd",
        type=float,
        help="可选：对照 API 的单张图片价格，用于计算 breakeven 批量",
    )
    report_parser.add_argument(
        "--idle-seconds",
        type=float,
        default=0.0,
        help="可选：模型加载完成后、生成开始前的额外 GPU 空闲秒数",
    )
    return parser


def main() -> None:
    """根据子命令运行 GPU 图片生成，或在本地计算并导出 Homework 1 成本报告。"""
    args = _build_parser().parse_args()
    if args.command == "run":
        config = _load_config(args.config)
        run_id = args.run_id or config["run"].get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("请用 --run-id 或配置中的 run.run_id 指定本次运行 ID。")
        safe_run_id = _safe_run_id(run_id)
        output_dir = args.output_dir or Path("/data/homework1") / safe_run_id
        metrics_path = run_generation(args.config, output_dir, safe_run_id)
        print(f"完成：metrics={metrics_path}", flush=True)
        return

    report_path = write_cost_report(
        metrics_path=args.metrics,
        output_path=args.output,
        startup_s=args.startup_seconds,
        gpu_hourly_usd=args.gpu_hourly_usd,
        api_price_usd=args.api_price_usd,
        idle_s=args.idle_seconds,
    )
    print(f"成本报告已生成：{report_path}", flush=True)


if __name__ == "__main__":
    main()
