"""SADO command line.

    sado run   <video>        run the pipeline over a video file
    sado kitti <sequence>     run the pipeline over a KITTI drive
    sado bench <video>        measure per-stage latency
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import cv2
import typer
from rich.console import Console
from rich.table import Table

from sado.core.pipeline import build_pipeline
from sado.detect.base import DetectorConfig
from sado.sources.video import VideoFileSource
from sado.core.types import HazardLevel

app = typer.Typer(add_completion=False, help="SADO perception pipeline")
console = Console()


def _run_stream(pipeline, source, *, save, jsonl, show, camera, label):
    from sado.viz.overlay import draw

    info = source.info
    writer = None
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(save), cv2.VideoWriter_fourcc(*"mp4v"), max(info.fps, 1.0),
            (info.width, info.height),
        )
    fh = None
    if jsonl:
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        fh = jsonl.open("w", encoding="utf-8")

    latencies: list[float] = []
    hazards: dict[str, int] = {}
    n = 0
    try:
        for frame, out in pipeline.run(source):
            n += 1
            latencies.append(out.stage_ms.get("total", 0.0))
            hazards[out.hazard.value] = hazards.get(out.hazard.value, 0) + 1
            if fh:
                fh.write(json.dumps(out.to_json_dict()) + "\n")
            if writer or show:
                annotated = draw(frame.image, out, camera=camera)
                if writer:
                    writer.write(annotated)
                if show:
                    cv2.imshow("SADO", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if n % 50 == 0:
                console.print(f"  frame {n:5d}  {out.action.value:<6} {out.reason[:60]}",
                              highlight=False)
    finally:
        if writer:
            writer.release()
        if fh:
            fh.close()
        if show:
            cv2.destroyAllWindows()

    _summary(label, n, latencies, hazards)
    if save:
        console.print(f"[green]annotated video -> {save}[/]")
    if jsonl:
        console.print(f"[green]decision log    -> {jsonl}[/]")


@app.command()
def run(
    video: Path = typer.Argument(..., help="Input video file"),
    save: Path | None = typer.Option(None, help="Write an annotated MP4 here"),
    jsonl: Path | None = typer.Option(None, help="Write one PerceptionOutput per line"),
    model: str = typer.Option("yolo11n.pt"),
    imgsz: int = typer.Option(640),
    conf: float = typer.Option(0.35),
    device: str = typer.Option("cpu", help="cpu | cuda (cuda means ROCm on this machine)"),
    width: int | None = typer.Option(None, help="Resize input to this width"),
    stride: int = typer.Option(1, help="Process every Nth frame"),
    max_frames: int | None = typer.Option(None),
    hfov: float = typer.Option(60.0, help="Horizontal FOV, degrees (guess if uncalibrated)"),
    cam_height: float = typer.Option(1.25, help="Camera height above ground, m"),
    cam_pitch: float = typer.Option(0.0, help="Camera downward pitch, degrees"),
    show: bool = typer.Option(False, help="Display a live window"),
    lanes: bool = typer.Option(True, help="Detect lanes (--no-lanes = straight corridor only)"),
    lane_model: str = typer.Option("hybrid", help="classical | twinlite | yolopv2 | hybrid"),
) -> None:
    """Run the pipeline over a video file."""
    source = VideoFileSource(video, max_frames=max_frames, stride=stride, resize_width=width)
    info = source.info
    console.print(f"[bold]{info.name}[/] {info.width}x{info.height} @ {info.fps:.1f}fps "
                  f"frames={info.frame_count}")

    pipeline = build_pipeline(
        source_width=info.width,
        source_height=info.height,
        detector_cfg=DetectorConfig(model=model, imgsz=imgsz, conf=conf, device=device),
        hfov_deg=hfov,
        camera_height_m=cam_height,
        camera_pitch_deg=cam_pitch,
        lanes=lanes,
        lane_model=lane_model,
    )
    for w in pipeline.policy.check_geometry(pipeline.cfg.camera):
        console.print(f"[yellow]config warning:[/] {w}")
    pipeline.detector.warmup(info.height, info.width)

    with source:
        _run_stream(pipeline, source, save=save, jsonl=jsonl, show=show,
                    camera=pipeline.cfg.camera, label=info.name)


@app.command()
def kitti(
    sequence: Path = typer.Argument(..., help="KITTI drive directory (…_sync)"),
    save: Path | None = typer.Option(None),
    jsonl: Path | None = typer.Option(None),
    model: str = typer.Option("yolo11n.pt"),
    imgsz: int = typer.Option(640),
    device: str = typer.Option("cpu"),
    max_frames: int | None = typer.Option(None),
    cam_height: float = typer.Option(1.65, help="KITTI camera height, m"),
    cam_pitch: float = typer.Option(0.0),
    show: bool = typer.Option(False),
    lanes: bool = typer.Option(True, help="Detect lanes (--no-lanes = straight corridor only)"),
    lane_model: str = typer.Option("hybrid", help="classical | twinlite | yolopv2 | hybrid"),
) -> None:
    """Run the pipeline over a KITTI drive, using its real calibration."""
    from sado.datasets.kitti import KittiSequenceSource, load_camera

    camera = load_camera(sequence.parent, camera_height_m=cam_height, pitch_deg=cam_pitch)
    source = KittiSequenceSource(sequence, max_frames=max_frames)
    info = source.info
    if (camera.width, camera.height) != (info.width, info.height):
        camera = camera.scaled(info.width, info.height)

    console.print(f"[bold]{info.name}[/] {info.width}x{info.height} @ {info.fps:.1f}fps "
                  f"frames={info.frame_count}")
    console.print(f"real calibration: fx={camera.fx:.1f} cy={camera.cy:.1f}")

    pipeline = build_pipeline(
        source_width=info.width,
        source_height=info.height,
        detector_cfg=DetectorConfig(model=model, imgsz=imgsz, device=device),
        camera=camera,
        lanes=lanes,
        lane_model=lane_model,
    )
    for w in pipeline.policy.check_geometry(camera):
        console.print(f"[yellow]config warning:[/] {w}")
    pipeline.detector.warmup(info.height, info.width)

    _run_stream(pipeline, source, save=save, jsonl=jsonl, show=show,
                camera=camera, label=info.name)


@app.command()
def bench(
    video: Path = typer.Argument(...),
    frames: int = typer.Option(60),
    model: str = typer.Option("yolo11n.pt"),
    imgsz: int = typer.Option(640),
    width: int | None = typer.Option(None),
    device: str = typer.Option("cpu"),
) -> None:
    """Measure per-stage latency: the input to the stopping-distance budget."""
    source = VideoFileSource(video, max_frames=frames, resize_width=width)
    info = source.info
    pipeline = build_pipeline(
        source_width=info.width,
        source_height=info.height,
        detector_cfg=DetectorConfig(model=model, imgsz=imgsz, device=device),
    )
    pipeline.detector.warmup(info.height, info.width)

    stages: dict[str, list[float]] = {}
    with source:
        for _, out in pipeline.run(source):
            for k, v in out.stage_ms.items():
                stages.setdefault(k, []).append(v)

    table = Table(title=f"Latency over {len(stages.get('total', []))} frames "
                        f"({info.width}x{info.height}, imgsz={imgsz}, {device})")
    for col in ("stage", "mean ms", "p50", "p95", "max"):
        table.add_column(col, justify="right")
    for name in ("detect", "track", "range", "lanes", "decide", "total"):
        vals = stages.get(name)
        if not vals:
            continue
        ordered = sorted(vals)
        p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
        table.add_row(name, f"{statistics.mean(vals):.1f}", f"{statistics.median(vals):.1f}",
                      f"{p95:.1f}", f"{max(vals):.1f}")
    console.print(table)

    total = stages.get("total")
    if total:
        mean_ms = statistics.mean(total)
        console.print(f"\nthroughput: [bold]{1000 / mean_ms:.1f} fps[/]")
        console.print("distance travelled before a decision exists:")
        for speed in (1.0, 2.0, 5.0, 13.9):
            console.print(f"  at {speed:5.1f} m/s ({speed * 3.6:5.1f} km/h): "
                          f"{speed * mean_ms / 1000:.3f} m")


def _summary(label: str, n: int, latencies: list[float], hazards: dict[str, int]) -> None:
    if not n:
        console.print("[red]no frames processed[/]")
        return
    table = Table(title=f"{label}: {n} frames")
    table.add_column("metric")
    table.add_column("value", justify="right")
    ordered = sorted(latencies)
    table.add_row("mean latency", f"{statistics.mean(latencies):.1f} ms")
    table.add_row("p95 latency", f"{ordered[min(len(ordered) - 1, int(0.95 * n))]:.1f} ms")
    table.add_row("throughput", f"{1000 / statistics.mean(latencies):.1f} fps")
    for level in HazardLevel:
        c = hazards.get(level.value, 0)
        if c:
            table.add_row(f"frames {level.value}", f"{c}  ({100 * c / n:.1f}%)")
    console.print(table)


if __name__ == "__main__":
    app()
