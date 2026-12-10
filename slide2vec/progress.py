from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Callable

import pandas as pd


logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class ProgressEvent:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class TilingProgressSnapshot:
    total: int
    completed: int
    failed: int
    pending: int
    discovered_tiles: int


class NullProgressReporter:
    def emit(self, event: ProgressEvent) -> None:
        return None

    def close(self) -> None:
        return None

    def write_log(self, message: str, *, stream=None) -> None:
        target = stream or sys.stdout
        print(message, file=target, flush=True)


#: Per-batch kinds :class:`JsonlProgressReporter` drops between writes when given an interval.
_RATE_LIMITED_KINDS = frozenset({"embedding.batch.timing", "embedding.tile.progress"})


def _is_final_tile_progress(event: ProgressEvent) -> bool:
    """A slide's last tile count, which a rate-limited reporter still writes so totals end exact."""
    if event.kind != "embedding.tile.progress":
        return False
    processed = event.payload.get("processed")
    total = event.payload.get("total")
    return processed is not None and total is not None and processed >= total


class JsonlProgressReporter:
    """Append progress events to a jsonl file, one JSON object per line.

    With ``min_interval_s``, it writes at most one ``embedding.batch.timing`` and one
    ``embedding.tile.progress`` event per interval, timed by ``clock``. A slide's final tile
    count (``processed >= total``) and every other kind are always written. An ``OSError``
    while writing logs one warning and stops the reporter; it never fails the run.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        rank: int | None = None,
        progress_label: str | None = None,
        min_interval_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        base_path = Path(path)
        self.path = ranked_progress_events_path(base_path, rank=rank) if rank is not None else base_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", buffering=1)
        self.progress_label = progress_label
        self.min_interval_s = min_interval_s
        self._clock = clock
        self._last_written_at: dict[str, float] = {}
        self._write_failed = False

    def _rate_limited(self, event: ProgressEvent) -> bool:
        if self.min_interval_s is None or event.kind not in _RATE_LIMITED_KINDS:
            return False
        now = self._clock()
        last = self._last_written_at.get(event.kind)
        if last is not None and now - last < self.min_interval_s and not _is_final_tile_progress(event):
            return True
        self._last_written_at[event.kind] = now
        return False

    def emit(self, event: ProgressEvent) -> None:
        if self._write_failed or self._rate_limited(event):
            return
        payload = {
            "kind": event.kind,
            "payload": _with_progress_label(event.payload, self.progress_label),
            "timestamp": time.time(),
        }
        try:
            self._handle.write(json.dumps(payload, sort_keys=True) + "\n")
            self._handle.flush()
        except OSError as exc:
            self._stop_writing(exc)

    def _stop_writing(self, exc: OSError) -> None:
        """Progress reporting must never fail an extraction: warn once, then go quiet."""
        if self._write_failed:
            return
        self._write_failed = True
        logger.warning("Stopped writing progress events to %s after an error: %s", self.path, exc)

    def close(self) -> None:
        try:
            self._handle.close()
        except OSError as exc:
            self._stop_writing(exc)

    def write_log(self, message: str, *, stream=None) -> None:
        target = stream or sys.stdout
        print(message, file=target, flush=True)


def _format_backend_selected_message(payload: dict[str, Any]) -> str:
    reason = payload.get("reason")
    if reason:
        return f"[backend] {payload['sample_id']}: {reason}"
    return f"[backend] {payload['sample_id']}: using {payload['backend']}"


def _format_mask_backend_selected_message(payload: dict[str, Any]) -> str:
    sample_id = payload["sample_id"]
    mask_path = payload.get("mask_path")
    reason = payload.get("reason")
    if reason:
        return f"[mask backend] {sample_id} ({mask_path}): {reason}"
    return f"[mask backend] {sample_id} ({mask_path}): using {payload['backend']}"


def _empty_masks_suffix(payload: dict[str, Any]) -> str:
    """Render ``, empty_masks=N`` only when a precomputed mask resolved empty (N > 0).

    hs2p (>=4.3.0) folds the running ``empty_masks`` count into its tissue/tiling progress
    payloads and forwards them verbatim through the bridge. Zero is the common path, so we
    stay silent then and surface the count only when there is something to flag.
    """
    try:
        count = int(payload.get("empty_masks", 0))
    except (TypeError, ValueError):
        return ""
    return f", empty_masks={count}" if count > 0 else ""


class PlainTextCliProgressReporter:
    def __init__(self, *, stream=None) -> None:
        self.stream = stream or sys.stdout
        self._last_line_by_kind: dict[str, tuple[float, str]] = {}

    def emit(self, event: ProgressEvent) -> None:
        kind = event.kind
        payload = event.payload
        line = self._format_line(kind, payload)
        if line is None:
            return
        if kind in {"tiling.progress", "preview.progress", "embedding.tile.progress"}:
            now = time.monotonic()
            last = self._last_line_by_kind.get(kind)
            if last is not None and last[1] == line and (now - last[0]) < 1.0:
                return
            self._last_line_by_kind[kind] = (now, line)
        print(line, file=self.stream, flush=True)

    def close(self) -> None:
        return None

    def write_log(self, message: str, *, stream=None) -> None:
        print(message, file=stream or self.stream, flush=True)

    def _format_line(self, kind: str, payload: dict[str, Any]) -> str | None:
        if kind == "run.started":
            return (
                f"Starting slide2vec run: {payload['slide_count']} slide(s), "
                f"model={payload['model_name']} level={payload['level']} output={payload['output_dir']}"
            )
        if kind == "tissue.started":
            return f"Resolving tissue masks ({payload['total']} total)..."
        if kind == "tissue.progress":
            return (
                f"Tissue resolution: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed{_empty_masks_suffix(payload)}"
            )
        if kind == "tissue.finished":
            return (
                f"Tissue resolution finished: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed{_empty_masks_suffix(payload)}"
            )
        if kind == "tiling.started":
            return f"Tiling slides ({payload['slide_count']} total)..."
        if kind == "tiling.progress":
            return (
                f"Tiling progress: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed"
            )
        if kind == "tiling.finished":
            return (
                f"Tiling finished: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed, {payload['discovered_tiles']} tiles"
                f"{_empty_masks_suffix(payload)}"
            )
        if kind == "tiling.summary":
            return (
                f"Tiling summary: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed, {payload['discovered_tiles']} tiles"
            )
        if kind == "preview.started":
            return f"Generating previews ({payload['total']} total)..."
        if kind == "preview.progress":
            return (
                f"Preview generation: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed"
            )
        if kind == "preview.finished":
            return (
                f"Preview generation finished: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed"
            )
        if kind == "model.loading":
            return f"Loading model {payload['model_name']}..."
        if kind == "model.ready":
            return f"Model {payload['model_name']} ready on {payload['device']}"
        if kind == "embedding.started":
            return f"Embedding slides ({payload['slide_count']} total)..."
        if kind == "embedding.resume":
            return (
                f"Resume: skipped {payload['skipped_slide_count']} already processed slide(s); "
                f"{payload['pending_slide_count']} pending"
            )
        if kind == "embedding.assignment.started":
            return f"Assigning slides across {payload['num_gpus']} GPU(s)..."
        if kind == "embedding.assignment.finished":
            return (
                f"Slide assignment complete: {payload['slide_count']} slide(s) across "
                f"{payload['num_gpus']} GPU(s)"
            )
        if kind == "embedding.slide.started":
            return f"Embedding {_progress_subject(payload)} ({payload['total_tiles']} tiles)..."
        if kind == "embedding.tile.progress":
            return (
                f"Embedding {_progress_subject(payload)}: "
                f"{payload['processed']}/{payload['total']} {payload['unit']}s"
            )
        if kind == "aggregation.started":
            return f"Aggregating slide embedding for {_progress_subject(payload)}..."
        if kind == "embedding.slide.finished":
            return f"Completed {_progress_subject(payload)} ({payload['num_tiles']} tiles)"
        if kind == "embedding.finished":
            skipped_text = (
                f", {payload['slides_skipped']} skipped"
                if "slides_skipped" in payload
                else ""
            )
            return (
                f"Embedding finished: {payload['slides_completed']}/{payload['slide_count']} slides, "
                f"{payload['tile_artifacts']} tile artifacts, {payload['slide_artifacts']} slide artifacts"
                f"{skipped_text}"
            )
        if kind == "backend.selected":
            return _format_backend_selected_message(payload)
        if kind == "mask_backend.selected":
            return _format_mask_backend_selected_message(payload)
        if kind == "run.finished":
            return f"Run finished successfully. Logs: {payload['logs_dir']}"
        if kind == "run.failed":
            return f"Run failed during {payload['stage']}: {payload['error']}"
        return None


class RichCliProgressReporter:
    def __init__(self, *, output_dir: str | Path | None = None, console=None) -> None:
        from rich.console import Console
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.console = console or Console()
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console,
            transient=False,
        )
        self._progress_started = False
        self._task_ids: dict[str, int] = {}
        self._model_loading_counts: dict[str, int] = {}
        self._model_loading_devices: dict[str, set[str]] = {}

    def _ensure_progress_started(self) -> None:
        if not self._progress_started:
            self.progress.start()
            self._progress_started = True

    def emit(self, event: ProgressEvent) -> None:
        kind = event.kind
        payload = event.payload
        if kind == "run.started":
            self.console.print(
                f"[bold]slide2vec[/bold] {payload['model_name']} ({payload['level']}) on {payload['device_mode']} "
                f"for {payload['slide_count']} slide(s)"
            )
            return
        if kind == "tissue.started":
            self._ensure_progress_started()
            self.progress.print(f"Resolving tissue masks ({payload['total']} total)...")
            self._task_ids["tissue"] = self.progress.add_task("Resolving tissue masks", total=payload["total"])
            return
        if kind == "tissue.progress":
            task_id = self._task_ids.get("tissue")
            if task_id is not None:
                self.progress.update(
                    task_id,
                    completed=payload["completed"] + payload["failed"],
                    description=(
                        f"Resolving tissue masks ({payload['completed']}/{payload['total']} resolved"
                        f"{_empty_masks_suffix(payload)})"
                    ),
                )
            return
        if kind == "tissue.finished":
            task_id = self._task_ids.pop("tissue", None)
            if task_id is not None:
                self.progress.remove_task(task_id)
            self.progress.print(
                f"Tissue resolution finished: {payload['completed']}/{payload['total']} complete, "
                f"{payload['failed']} failed{_empty_masks_suffix(payload)}"
            )
            return
        if kind == "tiling.started":
            self._ensure_progress_started()
            self._task_ids["tiling"] = self.progress.add_task("Tiling slides", total=payload["slide_count"])
            self.progress.refresh()
            self.progress.print(f"Tiling slides ({payload['slide_count']} total)...")
            return
        if kind == "tiling.progress":
            task_id = self._task_ids.get("tiling")
            if task_id is not None:
                self.progress.update(
                    task_id,
                    completed=payload["completed"] + payload["failed"],
                    description=f"Tiling slides ({payload['completed']}/{payload['total']} resolved)",
                )
            return
        if kind == "tiling.finished":
            task_id = self._task_ids.get("tiling")
            if task_id is not None:
                self.progress.update(task_id, completed=payload["completed"] + payload["failed"])
            if task_id is not None:
                self.progress.remove_task(task_id)
                self._task_ids.pop("tiling", None)
            empty_masks_suffix = _empty_masks_suffix(payload)
            if empty_masks_suffix:
                self.progress.print(
                    f"Tiling finished: {payload['completed']}/{payload['total']} complete, "
                    f"{payload['failed']} failed, {payload['discovered_tiles']} tiles"
                    f"{empty_masks_suffix}"
                )
            return
        if kind == "tiling.summary":
            self._print_summary(
                "Tiling Summary",
                [
                    ("Slides", str(payload["total"])),
                    ("Completed", str(payload["completed"])),
                    ("Failed", str(payload["failed"])),
                    ("Tiles", str(payload["discovered_tiles"])),
                ],
            )
            return
        if kind == "preview.started":
            self._ensure_progress_started()
            total = int(payload["total"])
            if total <= 0:
                return
            self._task_ids["preview"] = self.progress.add_task("Generating previews", total=total)
            return
        if kind == "preview.progress":
            task_id = self._task_ids.get("preview")
            if task_id is not None:
                self.progress.update(
                    task_id,
                    completed=payload["completed"] + payload["failed"],
                    description=f"Generating previews ({payload['completed']}/{payload['total']} rendered)",
                )
            return
        if kind == "preview.finished":
            task_id = self._task_ids.get("preview")
            if task_id is not None:
                self.progress.update(task_id, completed=payload["completed"] + payload["failed"])
                self.progress.remove_task(task_id)
                self._task_ids.pop("preview", None)
            return
        if kind == "model.loading":
            self._ensure_progress_started()
            model_name = str(payload["model_name"])
            count = self._model_loading_counts.get(model_name, 0) + 1
            self._model_loading_counts[model_name] = count
            task_id = self._task_ids.get("model_loading")
            description = _model_loading_description(model_name, count)
            if task_id is None:
                self._task_ids["model_loading"] = self.progress.add_task(
                    description,
                    total=None,
                )
            else:
                self.progress.update(task_id, description=description)
            return
        if kind == "model.ready":
            model_name = str(payload["model_name"])
            device = str(payload["device"])
            remaining = self._model_loading_counts.get(model_name, 0)
            if remaining <= 0:
                self.console.print(
                    f"[green]Model [bold]{model_name}[/bold] ready[/green] on {device}"
                )
                return
            devices = self._model_loading_devices.setdefault(model_name, set())
            devices.add(device)
            remaining -= 1
            if remaining > 0:
                self._model_loading_counts[model_name] = remaining
                task_id = self._task_ids.get("model_loading")
                if task_id is not None:
                    self.progress.update(
                        task_id,
                        description=_model_loading_description(model_name, remaining),
                    )
                return
            self._model_loading_counts.pop(model_name, None)
            devices = self._model_loading_devices.pop(model_name, set())
            task_id = self._task_ids.pop("model_loading", None)
            if task_id is not None:
                self.progress.remove_task(task_id)
            if len(devices) > 1:
                self.console.print(
                    f"[green]Model [bold]{model_name}[/bold] ready[/green] on {len(devices)} GPUs"
                )
            else:
                self.console.print(
                    f"[green]Model [bold]{model_name}[/bold] ready[/green] on {device}"
                )
            return
        if kind == "embedding.started":
            self._ensure_progress_started()
            self._task_ids["embedding"] = self.progress.add_task("Embedding slides", total=payload["slide_count"])
            return
        if kind == "embedding.resume":
            skipped = int(payload["skipped_slide_count"])
            pending = int(payload["pending_slide_count"])
            total = int(payload["total_slide_count"])
            if skipped > 0:
                self.console.print(
                    f"Resume: skipped {skipped} already processed slide(s); {pending}/{total} pending"
                )
            task_id = self._task_ids.get("embedding")
            if task_id is not None:
                self.progress.update(
                    task_id,
                    total=pending,
                    completed=0,
                    description=f"Embedding slides ({pending} pending, {skipped} skipped)",
                )
            return
        if kind == "embedding.assignment.started":
            self._ensure_progress_started()
            self._task_ids["embedding_assignment"] = self.progress.add_task(
                f"Assigning slides across {payload['num_gpus']} GPUs",
                total=None,
            )
            self.console.print(f"Assigning slides across {payload['num_gpus']} GPUs...")
            return
        if kind == "embedding.assignment.finished":
            task_id = self._task_ids.pop("embedding_assignment", None)
            if task_id is not None:
                self.progress.remove_task(task_id)
            self.console.print(
                f"Slide assignment complete: {payload['slide_count']} slides across {payload['num_gpus']} GPUs"
            )
            return
        if kind == "embedding.slide.started":
            self._ensure_progress_started()
            tile_task_key = _progress_task_key("tiles", payload)
            tile_task = self._task_ids.get(tile_task_key)
            description = _progress_subject(payload)
            if tile_task is None:
                self._task_ids[tile_task_key] = self.progress.add_task(
                    description,
                    total=payload["total_tiles"],
                )
            else:
                self.progress.update(
                    tile_task,
                    description=description,
                    total=payload["total_tiles"],
                    completed=0,
                    visible=True,
                )
            return
        if kind == "embedding.tile.progress":
            task_id = self._task_ids.get(_progress_task_key("tiles", payload))
            if task_id is not None:
                self.progress.update(task_id, completed=payload["processed"], total=payload["total"])
            return
        if kind == "aggregation.started":
            self._ensure_progress_started()
            aggregation_task_key = _progress_task_key("aggregation", payload)
            description = f"Aggregating {_progress_subject(payload)}"
            if aggregation_task_key not in self._task_ids:
                self._task_ids[aggregation_task_key] = self.progress.add_task(
                    description,
                    total=None,
                )
            else:
                self.progress.update(self._task_ids[aggregation_task_key], description=description)
            return
        if kind == "aggregation.finished":
            task_id = self._task_ids.get(_progress_task_key("aggregation", payload))
            if task_id is not None:
                self.progress.remove_task(task_id)
                self._task_ids.pop(_progress_task_key("aggregation", payload), None)
            return
        if kind == "embedding.slide.finished":
            embed_task = self._task_ids.get("embedding")
            if embed_task is not None:
                self.progress.advance(embed_task, 1)
            tile_task = self._task_ids.get(_progress_task_key("tiles", payload))
            if tile_task is not None:
                self.progress.update(tile_task, completed=payload["num_tiles"])
            return
        if kind == "embedding.finished":
            self._print_summary(
                "Embedding Summary",
                _embedding_summary_rows(payload),
            )
            return
        if kind == "backend.selected":
            self.console.print(_format_backend_selected_message(payload))
            return
        if kind == "mask_backend.selected":
            self.console.print(_format_mask_backend_selected_message(payload))
            return
        if kind == "run.finished":
            self._print_summary(
                "Run Complete",
                [
                    ("Output", payload["output_dir"]),
                    ("Logs", payload["logs_dir"]),
                ],
            )
            return
        if kind == "run.failed":
            self._print_summary(
                "Run Failed",
                [
                    ("Stage", payload["stage"]),
                    ("Error", payload["error"]),
                ],
            )
            return

    def close(self) -> None:
        if self._progress_started:
            self.progress.stop()

    def _print_summary(self, title: str, rows: list[tuple[str, str]]) -> None:
        from rich.panel import Panel
        from rich.table import Table

        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan")
        table.add_column()
        for key, value in rows:
            table.add_row(key, value)
        self.console.print(Panel.fit(table, title=title, border_style="blue"))

    def write_log(self, message: str, *, stream=None) -> None:
        self.console.print(message, markup=False, highlight=False, soft_wrap=True)


_NULL_REPORTER = NullProgressReporter()
_ACTIVE_REPORTER: ContextVar[Any] = ContextVar("slide2vec_active_progress_reporter", default=_NULL_REPORTER)


def create_cli_progress_reporter(*, output_dir: str | Path | None = None, stream=None):
    try:
        from rich.console import Console
    except ImportError:
        return PlainTextCliProgressReporter(stream=stream)
    console = Console(file=stream or sys.stdout)
    if not console.is_terminal:
        return PlainTextCliProgressReporter(stream=stream or sys.stdout)
    return RichCliProgressReporter(output_dir=output_dir, console=console)


def create_api_progress_reporter(*, output_dir: str | Path | None = None, stream=None):
    try:
        from rich.console import Console
    except ImportError:
        if _is_notebook_session() or _stream_is_interactive(stream):
            return PlainTextCliProgressReporter(stream=stream or sys.stdout)
        return NullProgressReporter()
    if _is_notebook_session():
        console_kwargs = {}
        if stream is not None:
            console_kwargs["file"] = stream
        else:
            console_kwargs["force_jupyter"] = True
        console = Console(**console_kwargs)
        return RichCliProgressReporter(output_dir=output_dir, console=console)
    console = Console(file=stream or sys.stdout)
    if not console.is_terminal:
        return NullProgressReporter()
    return RichCliProgressReporter(output_dir=output_dir, console=console)


def get_progress_reporter():
    return _ACTIVE_REPORTER.get()


@contextmanager
def activate_progress_reporter(reporter):
    token = _ACTIVE_REPORTER.set(reporter)
    try:
        yield reporter
    finally:
        try:
            reporter.close()
        finally:
            _ACTIVE_REPORTER.reset(token)


def emit_progress(kind: str, **payload: Any) -> None:
    get_progress_reporter().emit(ProgressEvent(kind=kind, payload=payload))


def emit_progress_event(event: ProgressEvent) -> None:
    get_progress_reporter().emit(event)


def emit_progress_log(message: str, *, stream=None) -> None:
    reporter = get_progress_reporter()
    if hasattr(reporter, "write_log"):
        reporter.write_log(message, stream=stream)
        return
    target = stream or sys.stdout
    print(message, file=target, flush=True)


def ranked_progress_events_path(base_path: str | Path, *, rank: int) -> Path:
    path = Path(base_path)
    return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def _model_loading_description(model_name: str, worker_count: int) -> str:
    if worker_count <= 1:
        return f"Loading model [bold]{model_name}[/bold]..."
    return f"Loading model [bold]{model_name}[/bold] on {worker_count} GPUs..."


def _with_progress_label(payload: dict[str, Any], progress_label: str | None) -> dict[str, Any]:
    if progress_label is None or "progress_label" in payload:
        return dict(payload)
    tagged_payload = dict(payload)
    tagged_payload["progress_label"] = progress_label
    return tagged_payload


def _progress_label(payload: dict[str, Any]) -> str | None:
    label = payload.get("progress_label")
    if label is None or label == "":
        return None
    return str(label)


def _progress_subject(payload: dict[str, Any]) -> str:
    sample_id = str(payload["sample_id"])
    label = _progress_label(payload)
    if label is None:
        return sample_id
    return f"{label}: {sample_id}"


def _progress_task_key(base: str, payload: dict[str, Any]) -> str:
    label = _progress_label(payload)
    if label is None:
        return base
    return f"{base}:{label}"


def _is_notebook_session() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    if shell is None:
        return False
    return shell.__class__.__name__ == "ZMQInteractiveShell"


def _stream_is_interactive(stream=None) -> bool:
    target = stream or sys.stdout
    isatty = getattr(target, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except Exception:
        return False


def _embedding_summary_rows(payload: dict[str, Any]) -> list[tuple[str, str]]:
    slide_count = int(payload["slide_count"])
    completed = int(payload["slides_completed"])
    failed = max(0, slide_count - completed)
    rows = [
        ("Slides w/ tiles", str(slide_count)),
        ("Completed", str(completed)),
        ("Failed", str(failed)),
    ]
    if "slides_skipped" in payload:
        rows.insert(2, ("Skipped", str(payload["slides_skipped"])))
    return rows


def read_progress_events(
    base_path: str | Path,
    *,
    offsets: dict[Path, int] | None = None,
) -> tuple[list[ProgressEvent], dict[Path, int]]:
    path = Path(base_path)
    known_offsets = dict(offsets or {})
    candidates = [path]
    candidates.extend(sorted(path.parent.glob(f"{path.stem}.rank*{path.suffix}")))
    events: list[ProgressEvent] = []
    for candidate in candidates:
        if not candidate.exists():
            continue
        offset = known_offsets.get(candidate, 0)
        last_good_offset = offset
        try:
            with candidate.open("r", encoding="utf-8") as handle:
                handle.seek(offset)
                while True:
                    line = handle.readline()
                    if line == "":
                        known_offsets[candidate] = last_good_offset
                        break
                    stripped = line.strip()
                    if not stripped:
                        last_good_offset = handle.tell()
                        continue
                    try:
                        payload = json.loads(stripped)
                    except json.JSONDecodeError:
                        if not line.endswith("\n"):
                            known_offsets[candidate] = last_good_offset
                            break
                        raise
                    events.append(ProgressEvent(kind=payload["kind"], payload=dict(payload.get("payload", {}))))
                    last_good_offset = handle.tell()
        except FileNotFoundError:
            continue
    return events, known_offsets


def read_tiling_progress_snapshot(process_list_path: str | Path, *, expected_total: int) -> TilingProgressSnapshot | None:
    path = Path(process_list_path)
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    if "tiling_status" not in df.columns:
        return None
    statuses = df["tiling_status"].fillna("tbp").astype(str)
    completed = int((statuses == "success").sum())
    failed = int(statuses.isin({"failed", "error"}).sum())
    total = max(int(expected_total), int(len(df)))
    pending = max(0, total - completed - failed)
    discovered_tiles = 0
    if "num_tiles" in df.columns:
        discovered_tiles = int(pd.to_numeric(df["num_tiles"], errors="coerce").fillna(0).sum())
    return TilingProgressSnapshot(
        total=total,
        completed=completed,
        failed=failed,
        pending=pending,
        discovered_tiles=discovered_tiles,
    )
