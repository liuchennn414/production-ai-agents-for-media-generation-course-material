"""Lesson 04: Santa's gift cards as a batch pipeline: one GPU, six steps, N kids.

    kid profile -> text -> illustration -> card -> clip -> greeting -> mix

Every step is a plain function, so the notebook (nb-santa-cards.ipynb) can run it for one kid.
run() works step by step, not kid by kid: it loads one model, makes that step's file for every
kid, saves it to <out>/cards/<id>/, frees the GPU and moves on. Steps hand over through these
files only, and each file is written once, so <out> can be a mounted bucket.

    python code/batch_inference.py --n 10 --out runs/batch_inference/job-001
    python code/batch_inference.py --kids /data/inputs/kids.csv --n 10 --out /data/runs/batch_inference/job-001

In a Job, /data is your bucket: the kids' profiles come from it and the cards go to it.

The clip step runs Wan2.2 image-to-video, the largest model here: the full pipeline needs an H100.
The pipeline is deterministic: nothing judges or retries. Resuming after a preempted GPU is
Module 3. Adapted from https://github.com/mnrozhkov/santa-scale-challenge.

新手阅读提示：
- 插画由 Sana 生成；静态卡片是 Pillow 把插画、名字和祝福语排版出来，不是另一个生成模型。
- 视频片段由 Wan2.2 根据插画生成；问候语由 Kokoro 转成语音。
- 音乐不是本脚本生成的：mix 步骤读取 assets/4_jingle.mp3（或对应 mood 的现有 mp3），再和视频、语音合成。
- Job 会按步骤处理整批孩子：每个模型加载一次，再为所有孩子生成对应文件。
"""

from __future__ import annotations

import csv
import gc
import shutil
import statistics
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field, computed_field
from rich.console import Console

from common import load_pipeline
from models import KOKORO, SANA, WAN_I2V

if TYPE_CHECKING:
    from diffusers import SanaPipeline, WanImageToVideoPipeline
    from kokoro import KPipeline

# 课程素材目录：Job image 里也会把这些文件复制到 /assets。
ASSETS = Path(__file__).resolve().parent.parent / "assets"
# CSV 每行是一位孩子；必需列包括 id、name、age、wishlist、wish、greeting、prompt。
KIDS_CSV = ASSETS / "kids.csv"
FONTS = ASSETS / "fonts"
# mix 步骤的默认背景音乐；如果有 assets/<mood>.mp3，会优先使用那首。
DEFAULT_TRACK = ASSETS / "4_jingle.mp3"

# 最终静态卡片的宽、高，单位是像素。
CARD_SIZE = (1024, 1224)
# 插画在卡片上的位置：(左边距, 上边距, 宽, 高)。这个区域采用视频片段的长宽比，
# 这样 mix 时可以把动画放回插画位置。
SLOT = (40, 40, 944, 544)
# 背景音乐音量调低，让问候语更清楚。
MUSIC_VOLUME = 0.2
# 交给视频模型的动作描述：它会尝试让静态插画产生轻微动态。
MOTION = (
    "Gentle storybook motion: a slow camera drift across the illustration, softly falling snow "
    "and warm twinkling lights. No people, no faces, no text, no letters, no watermarks."
)

# Job logs aren't a terminal: soft_wrap keeps each log line on one line.
console = Console(soft_wrap=True, markup=False)


def log(message: str) -> None:
    """Print one timestamped line; in a Job it shows up in `nebius ai job logs`."""
    console.print(f"{time.strftime('%H:%M:%S')} {message}")


# --- records ------------------------------------------------------------------------------------


class Step(StrEnum):
    """可单独选择的 pipeline 步骤；默认按 run() 中的顺序执行全部六步。"""

    TEXT = "text"
    ILLUSTRATION = "illustration"
    CARD = "card"
    CLIP = "clip"
    GREETING = "greeting"
    MIX = "mix"


Mood = Literal["warm", "playful", "dreamy", "adventurous", "cozy", "magical", "joyful", "calm"]


class KidProfile(BaseModel):
    """kids.csv 的一行资料。祝福语、问候语和插画 prompt 已经写好，不在这里调用语言模型。"""

    id: str
    name: str
    age: int = Field(ge=1, le=18)
    wishlist: str
    wish: str = Field(min_length=1)
    greeting: str = Field(min_length=1)
    prompt: str = Field(min_length=1)


class CardText(BaseModel):
    """后续步骤需要的文字资料；写入 cards/<id>/card.json，供本地步骤间传递。"""

    kid: KidProfile
    gifts: list[str] = Field(min_length=1, max_length=5)
    wish: str = Field(min_length=1)
    mood: Mood = "warm"
    greeting: str
    image_prompt: str


class StepMetrics(BaseModel):
    """一个步骤在整批任务中的计时：模型加载一次，每位孩子各记录一次生成耗时。"""

    # 没有模型的 CPU 步骤为 None；有模型的步骤记录一次加载（通常也包括下载）时间。
    load_s: float | None = None
    # kid_id -> 该孩子完成这个步骤所花的秒数。
    latency_s: dict[str, float] = Field(default_factory=dict)

    @computed_field
    @property
    def median_s(self) -> float | None:
        return round(statistics.median(self.latency_s.values()), 3) if self.latency_s else None

    @computed_field
    @property
    def total_s(self) -> float:
        return round((self.load_s or 0.0) + sum(self.latency_s.values()), 3)


class Billing(StrEnum):
    """How the Job is billed. The worker cannot see this; the Job command passes it."""

    REGULAR = "regular"
    PREEMPTIBLE = "preemptible"


class RunMetrics(BaseModel):
    """整次 Job 的摘要，最后写入 <out>/metrics_batch.json。

    GPU 名称由运行中的 CUDA 设备读取。region、platform、preset 和 billing
    需要由创建 Job 的命令传进来；小时价格不由 Job 自动提供。
    """

    n: int
    kids_csv: str
    gpu: str | None = None
    region: str | None = None
    platform: str | None = None
    preset: str | None = None
    billing: Billing | None = None
    started_at: str
    finished_at: str
    runtime_s: float
    steps: dict[Step, StepMetrics]


def load_kids(n: int, path: Path = KIDS_CSV) -> list[KidProfile]:
    """读取 CSV 前 n 行并验证字段；--n 10 就是前十位，不是随机抽样。"""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [KidProfile.model_validate(row) for row in rows[:n]]


def read_card(folder: Path) -> CardText:
    """读取 text 步骤保存的 card.json，恢复成后续步骤使用的 CardText。"""
    return CardText.model_validate_json((folder / "card.json").read_text())


# --- 1. text: gifts, wish, mood and the spoken greeting -----------------------------------------


def write_text(kid: KidProfile) -> CardText:
    """整理 CSV 里已有的文字资料；这里只复制/清理文字，不生成新文字。"""
    return CardText(
        kid=kid,
        gifts=[kid.wishlist],
        wish=kid.wish.strip(),
        mood="warm",
        greeting=kid.greeting.strip(),
        image_prompt=kid.prompt.strip(),
    )


# --- 2. illustration: Sana ----------------------------------------------------------------------


def load_image_model() -> SanaPipeline:
    """加载 Sana 插画模型到 GPU；模型版本和生成参数集中定义在 models.py。"""
    return load_pipeline(SANA)


def draw_illustration(pipe: SanaPipeline, prompt: str) -> Image.Image:
    """真正生成插画的函数：给 Sana 一段 prompt，返回一张 PIL 图片。"""
    import torch  # GPU-only package: imported where it's needed

    # 固定 seed 和模型设置，便于在相同环境下复现结果。
    generator = torch.Generator(device="cuda").manual_seed(SANA.seed)
    return pipe(prompt=prompt, **SANA.params, generator=generator).images[0]


# --- 3. card: Pillow, no GPU --------------------------------------------------------------------


def render_card(illustration: Image.Image, card: CardText) -> Image.Image:
    """用 Pillow 合成静态卡片：上方放插画，下方排孩子名字和祝福语；不调用生成模型。"""
    x, y, width, height = SLOT
    image = Image.new("RGB", CARD_SIZE, "#fffaf2")
    # 将插画裁切/缩放到卡片预留区域，再画上文字。
    image.paste(ImageOps.fit(illustration.convert("RGB"), (width, height)), (x, y))
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(str(FONTS / "Inter-Bold.ttf"), 64)
    body = ImageFont.truetype(str(FONTS / "Inter-Regular.ttf"), 38)
    headline = f"Merry Christmas, {card.kid.name}!"
    draw.text((512, 674), headline, font=title, fill="#b30000", anchor="mm")

    lines, line = [], ""  # wrap the wish to 880 px
    for word in card.wish.split():
        if draw.textlength(f"{line} {word}", font=body) > 880:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    draw.multiline_text(
        (512, 764), "\n".join(lines), font=body, fill="#2c3e50",
        anchor="ma", align="center", spacing=14,
    )
    return image


@contextmanager
def staged(out: Path) -> Iterator[Path]:
    """先写本地临时文件，完成后再复制到 out。

    bucket 挂载不适合需要回头修改文件头的写入方式；WAV/MP4 完成后再一次性复制。
    """
    with tempfile.NamedTemporaryFile(suffix=out.suffix) as tmp:
        path = Path(tmp.name)
        yield path
        shutil.copyfile(path, out)


# --- 4. clip: Wan2.2 image-to-video -------------------------------------------------------------


def load_video_model() -> WanImageToVideoPipeline:
    """加载 Wan2.2 图生视频模型；首次运行会下载权重到 Job 的临时模型缓存。"""
    import torch  # GPU-only packages: imported where they're needed
    from diffusers import WanImageToVideoPipeline

    pipe = WanImageToVideoPipeline.from_pretrained(WAN_I2V.model, torch_dtype=torch.bfloat16)
    return pipe.to("cuda")


def animate(pipe: WanImageToVideoPipeline, illustration: Path, out: Path) -> None:
    """把插画作为首帧交给 Wan2.2，生成无声 MP4；声音由之后的 mix 步骤加入。"""
    import torch  # GPU-only packages: imported where they're needed
    from diffusers.utils import export_to_video

    with Image.open(illustration) as still:
        first_frame = ImageOps.fit(still.convert("RGB"), WAN_I2V.size)
    generator = torch.Generator(device="cuda").manual_seed(WAN_I2V.seed)
    frames = pipe(image=first_frame, prompt=MOTION, **WAN_I2V.params, generator=generator).frames[0]
    with staged(out) as tmp:
        export_to_video(frames, str(tmp), fps=WAN_I2V.fps)  # fps must be explicit: the default is 10


# --- 5. greeting: Kokoro text-to-speech ---------------------------------------------------------


def load_voice() -> KPipeline:
    """加载 Kokoro 英语语音合成模型；问候语文本来自 CSV。"""
    from kokoro import KPipeline  # installed in the worker image and the DevLab, not on a laptop

    return KPipeline(lang_code=KOKORO.lang_code, repo_id=KOKORO.model)


def speak(voice: KPipeline, text: str, out: Path) -> float:
    """把文字转成语音，保存为 16-bit、单声道 WAV，并返回音频时长（秒）。"""
    import numpy as np  # comes with the GPU stack

    audio = np.concatenate([np.asarray(chunk) for _, _, chunk in voice(text, voice=KOKORO.voice)])
    with staged(out) as tmp, wave.open(str(tmp), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(KOKORO.sample_rate)
        f.writeframes((audio.clip(-1, 1) * 32767).astype("<i2").tobytes())
    return len(audio) / KOKORO.sample_rate


# --- 6. mix: ffmpeg, no GPU ---------------------------------------------------------------------


def pick_music(mood: str) -> Path:
    """选择已有的背景音乐文件；这里不会调用音乐生成模型。"""
    track = ASSETS / f"{mood}.mp3"
    return track if track.is_file() else DEFAULT_TRACK


def card_seconds(greeting: Path) -> float:
    """计算最终卡片视频时长：至少和动画片段一样长，也要留出完整问候语和半秒余量。"""
    with wave.open(str(greeting)) as f:
        greeting_s = f.getnframes() / f.getframerate()
    return max(WAN_I2V.duration_s, greeting_s + 0.5)


def mix(card: Path, clip: Path, greeting: Path, music: Path, out: Path, seconds: float) -> None:
    """用 ffmpeg 合成最终 MP4：静态卡片上播放动画，同时混合问候语和较轻的背景音乐。

    如果总时长超过动画或音乐本身长度，动画和音乐会循环播放。
    """
    import imageio_ffmpeg  # its own ffmpeg binary, the one export_to_video uses

    x, y, width, height = SLOT
    # ffmpeg 输入顺序：0=静态卡片，1=动画，2=问候语，3=背景音乐。
    # 先把动画缩放到卡片插画区域并叠上去，再把问候语与调低音量的音乐混音。
    graph = (
        f"[1:v]scale={width}:{height}[c];[0:v][c]overlay={x}:{y}[v];"
        f"[3:a]volume={MUSIC_VOLUME}[m];[2:a][m]amix=inputs=2:duration=longest:normalize=0[a]"
    )
    with staged(out) as tmp:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-loop", "1", "-framerate", str(WAN_I2V.fps), "-i", str(card),  # the still card
            "-stream_loop", "-1", "-i", str(clip),
            "-i", str(greeting),
            "-stream_loop", "-1", "-i", str(music),
            "-filter_complex", graph,
            "-map", "[v]", "-map", "[a]", "-t", f"{seconds:.2f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(tmp),
        ]
        subprocess.run(command, check=True)


# --- the batch run ------------------------------------------------------------------------------


def free_gpu() -> None:
    """删除模型对象后清理显存，避免下一个较大的模型加载时显存不足。"""
    import torch  # GPU-only package: imported where it's needed

    gc.collect()
    torch.cuda.empty_cache()


def gpu_name() -> str | None:
    """读取当前 CUDA GPU 名称；没有可用 GPU 时返回 None。"""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def load_model(step: Step, loader: Callable[[], Any], stats: StepMetrics) -> Any:
    """加载某一步的模型一次，记录加载耗时，并把结果写入 Job 日志。"""
    start = time.perf_counter()
    model = loader()
    elapsed = time.perf_counter() - start
    stats.load_s = round(elapsed, 3)
    log(f"{step} model loaded in {elapsed:.1f} s")
    return model


@contextmanager
def progress(step: Step, i: int, total: int, kid_id: str, stats: StepMetrics) -> Iterator[None]:
    """计时一个孩子的当前步骤，并输出一行可在 `nebius ai job logs` 中查看的日志。"""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    stats.latency_s[kid_id] = round(elapsed, 3)
    log(f"{step} {i}/{total} {kid_id} {elapsed:.1f} s")


def run(
    n: int = 10,
    out: Path = Path("runs/santa"),
    steps: Sequence[Step] = tuple(Step),
    kids_csv: Path = KIDS_CSV,
    region: str | None = None,
    platform: str | None = None,
    preset: str | None = None,
    billing: Billing | None = None,
) -> Path:
    """按步骤批量处理 CSV 前 n 位孩子，并返回 cards 输出目录。

    例如先为所有孩子生成插画，再为所有孩子制作卡片，而不是一个孩子完整做完才处理下一个。
    每步通过 cards/<id>/ 下的文件交接，最后写入 <out>/metrics_batch.json。
    """
    started_at = datetime.now(timezone.utc).isoformat()
    run_start = time.perf_counter()
    out = Path(out)
    # 读取输入并为每位孩子准备独立文件夹；Job 中 out 通常位于挂载的 /data 下。
    kids = load_kids(n, kids_csv)
    cards = out / "cards"
    folders = [cards / kid.id for kid in kids]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    steps_metrics: dict[Step, StepMetrics] = {Step(s): StepMetrics() for s in steps}
    log(f"{len(kids)} kids from {kids_csv}, steps: {', '.join(steps)}, out: {cards}")

    # 第 1 步：把 CSV 的现成文案和 prompt 整理到 card.json，后续步骤都从这里读取。
    if Step.TEXT in steps:
        stats = steps_metrics[Step.TEXT]
        for i, (kid, folder) in enumerate(zip(kids, folders), 1):
            with progress(Step.TEXT, i, len(kids), kid.id, stats):
                card = write_text(kid)
                (folder / "card.json").write_text(card.model_dump_json(indent=2))

    # 第 2 步：Sana 只加载一次，然后依次为整批孩子生成 illustration.png。
    if Step.ILLUSTRATION in steps:
        stats = steps_metrics[Step.ILLUSTRATION]
        pipe = load_model(Step.ILLUSTRATION, load_image_model, stats)
        for i, folder in enumerate(folders, 1):
            with progress(Step.ILLUSTRATION, i, len(folders), folder.name, stats):
                illustration = draw_illustration(pipe, read_card(folder).image_prompt)
                illustration.save(folder / "illustration.png")
        del pipe
        free_gpu()

    # 第 3 步：Pillow 在 CPU 上把插画、名字和祝福语排成 card.png。
    if Step.CARD in steps:
        stats = steps_metrics[Step.CARD]
        for i, folder in enumerate(folders, 1):
            with progress(Step.CARD, i, len(folders), folder.name, stats):
                with Image.open(folder / "illustration.png") as illustration:
                    render_card(illustration, read_card(folder)).save(folder / "card.png")

    # 第 4 步：Wan2.2 只加载一次，把每张插画变成无声 clip.mp4。
    if Step.CLIP in steps:
        stats = steps_metrics[Step.CLIP]
        pipe = load_model(Step.CLIP, load_video_model, stats)
        for i, folder in enumerate(folders, 1):
            with progress(Step.CLIP, i, len(folders), folder.name, stats):
                animate(pipe, folder / "illustration.png", folder / "clip.mp4")
        del pipe
        free_gpu()

    # 第 5 步：Kokoro 只加载一次，把每条问候语转成 greeting.wav。
    if Step.GREETING in steps:
        stats = steps_metrics[Step.GREETING]
        voice = load_model(Step.GREETING, load_voice, stats)
        for i, folder in enumerate(folders, 1):
            with progress(Step.GREETING, i, len(folders), folder.name, stats):
                speak(voice, read_card(folder).greeting, folder / "greeting.wav")
        del voice
        free_gpu()

    # 第 6 步：CPU 上用 ffmpeg 合成最终 card.mp4；音乐来自 pick_music() 选出的现有文件。
    if Step.MIX in steps:
        stats = steps_metrics[Step.MIX]
        for i, folder in enumerate(folders, 1):
            with progress(Step.MIX, i, len(folders), folder.name, stats):
                greeting = folder / "greeting.wav"
                music = pick_music(read_card(folder).mood)
                seconds = card_seconds(greeting)
                mix(folder / "card.png", folder / "clip.mp4", greeting, music,
                    folder / "card.mp4", seconds)

    # 保存整批运行信息和逐步骤耗时；后续课程 05 会用它计算成本。
    metrics = RunMetrics(
        n=len(kids),
        kids_csv=str(kids_csv),
        gpu=gpu_name(),
        region=region,
        platform=platform,
        preset=preset,
        billing=billing,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc).isoformat(),
        runtime_s=round(time.perf_counter() - run_start, 3),
        steps=steps_metrics,
    )
    metrics_path = out / "metrics_batch.json"
    metrics_path.write_text(metrics.model_dump_json(indent=2) + "\n")
    log(f"finished: {cards} (metrics: {metrics_path})")
    return cards


# --- command line -------------------------------------------------------------------------------

app = typer.Typer(add_completion=False)


@app.command()
def main(
    kids: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False,
            help="The kids' profiles (CSV). In a Job, a path on the bucket mount.",
        ),
    ] = KIDS_CSV,
    n: Annotated[int, typer.Option(min=1, max=200, help="How many kids from the CSV.")] = 10,
    out: Annotated[
        Path, typer.Option(help="Output folder. In a Job, a path on the bucket mount.")
    ] = Path("runs/santa"),
    step: Annotated[
        list[Step] | None,
        typer.Option(help="Run only these steps (repeat the option). Default: all six."),
    ] = None,
    region: Annotated[
        str | None,
        typer.Option(help="Region of the project, e.g. eu-north1. The Job does not tell the worker."),
    ] = None,
    platform: Annotated[
        str | None,
        typer.Option(help="GPU type, the Job's --platform, e.g. gpu-h100-sxm."),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(help="The Job's --preset, e.g. 1gpu-16vcpu-200gb."),
    ] = None,
    billing: Annotated[
        Billing | None,
        typer.Option(help="regular or preemptible, matching the Job."),
    ] = None,
) -> None:
    """命令行入口：默认处理前 10 位孩子并运行全部六步；可用 --n 和重复的 --step 调整。"""
    run(n, out, step or tuple(Step), kids, region, platform, preset, billing)


if __name__ == "__main__":
    app()
