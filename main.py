"""
Entry point for the Robot Voice Commander system.
Initialises all modules from config and runs the pipeline.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

from modules.audio import AudioCapture, Transcriber
from modules.vision import VideoCapture, ObjectDetector
from modules.llm import LLMClient
from modules.parser import ActionParser
from modules.context import ContextBuilder, PipelineContext
from pipeline import VoiceCommandPipeline

console = Console()

# ── Logging setup ──────────────────────────────────────────────────────────────

def setup_logging(cfg: dict) -> None:
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO"))

    handlers: list[logging.Handler] = [
        RichHandler(console=console, show_path=False, markup=True)
    ]

    if log_cfg.get("log_to_file"):
        log_file = Path(log_cfg.get("log_file", "logs/robot_voice.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers,
        force=True,
    )


# ── Config loader ──────────────────────────────────────────────────────────────

def load_config(path: str = "config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ── Terminal display helpers ───────────────────────────────────────────────────

def print_banner() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Robot Voice Commander[/bold cyan]\n"
            "[dim]ROS2 Jazzy · Whisper STT · YOLO v11 · Ollama LLM[/dim]",
            border_style="cyan",
        )
    )


def print_cycle_result(ctx: PipelineContext) -> None:
    """Renders a rich summary table after each pipeline cycle."""
    console.rule(f"[dim]Cycle #{ctx.cycle_id}[/dim]")

    if not ctx.transcription:
        console.print("[yellow]No transcription — skipping display[/yellow]")
        return

    # Transcription row
    console.print(f"[bold]Voice input:[/bold] [green italic]'{ctx.transcription}'[/green italic]")

    # Detections
    if ctx.detection_result and ctx.detection_result.detections:
        names = ", ".join(ctx.detection_result.object_names)
        console.print(
            f"[bold]Detected objects:[/bold] [cyan]{names}[/cyan] "
            f"[dim]({len(ctx.detection_result.detections)} detection(s))[/dim]"
        )
    else:
        console.print("[bold]Detected objects:[/bold] [dim]none[/dim]")

    if ctx.parse_error:
        console.print(f"[red bold]Parse error:[/red bold] {ctx.parse_error}")
        return

    if ctx.parsed_command is None:
        return

    cmd = ctx.parsed_command

    # Confidence badge
    conf_color = "green" if cmd.is_high_confidence else "yellow"
    console.print(
        f"[bold]Intent:[/bold] {cmd.intent}  "
        f"[{conf_color}]confidence={cmd.confidence:.2f}[/{conf_color}]"
    )

    if cmd.clarification_needed:
        console.print(
            f"[yellow bold]Clarification needed:[/yellow bold] {cmd.clarification_message}"
        )
        return

    # Actions table
    table = Table(show_header=True, header_style="bold magenta", box=None, padding=(0, 2))
    table.add_column("#", style="dim", width=3)
    table.add_column("Action", style="bold")
    table.add_column("Parameters")

    for i, action in enumerate(cmd.actions, 1):
        params_str = ", ".join(f"{k}={v}" for k, v in action.parameters.items())
        table.add_row(str(i), action.action.value, params_str or "[dim]—[/dim]")

    console.print(table)
    console.print()


# ── Module factory ─────────────────────────────────────────────────────────────

def build_pipeline(cfg: dict) -> VoiceCommandPipeline:
    vision_enabled: bool = cfg["vision"]["enabled"]

    console.print("[dim]Loading modules…[/dim]")

    audio_capture = AudioCapture(cfg["audio"])
    transcriber = Transcriber(cfg["whisper"])

    video_capture = None
    detector = None
    if vision_enabled:
        video_capture = VideoCapture(cfg["vision"])
        video_capture.start()
        detector = ObjectDetector(cfg["yolo"])

    llm_client = LLMClient(cfg["ollama"], cfg["robot"])
    action_parser = ActionParser()
    context_builder = ContextBuilder()

    pipeline = VoiceCommandPipeline(
        audio_capture=audio_capture,
        transcriber=transcriber,
        video_capture=video_capture,
        detector=detector,
        llm_client=llm_client,
        action_parser=action_parser,
        context_builder=context_builder,
        vision_enabled=vision_enabled,
    )

    console.print("[green]All modules ready.[/green]")
    return pipeline


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg_path = os.environ.get("RVC_CONFIG", "config/settings.yaml")

    try:
        cfg = load_config(cfg_path)
    except FileNotFoundError:
        console.print(f"[red]Config file not found: {cfg_path}[/red]")
        sys.exit(1)

    setup_logging(cfg)
    print_banner()

    try:
        pipeline = build_pipeline(cfg)
    except ConnectionError as exc:
        console.print(f"[red bold]Startup error:[/red bold] {exc}")
        sys.exit(1)
    except Exception as exc:
        console.print(f"[red bold]Fatal error during init:[/red bold] {exc}")
        raise

    pipeline.run_forever(on_command=print_cycle_result)


if __name__ == "__main__":
    main()
