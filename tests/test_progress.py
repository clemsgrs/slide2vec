import io
import json
import subprocess
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from slide2vec.api import PreprocessingConfig
from slide2vec.runtime import (
    artifacts_collect,
    batching,
    distributed,
    distributed_stage,
    embedding_pipeline,
    persistence,
    persist_callbacks,
    process_list,
    tiling_pipeline,
)
from tests.tiling_helpers import tiling_config


def _noop_declare_encoder_input(*args, **kwargs):
    """Stand-in models declare nothing: these tests stub ``_load_backend`` outright."""
    return None

DEFAULT_PREPROCESSING = PreprocessingConfig(tiling=tiling_config(0.5, 224))


class RecordingReporter:
    def __init__(self):
        self.events = []
        self.log_lines = []

    def emit(self, event):
        self.events.append(event)

    def close(self):
        return None

    def write_log(self, message, *, stream=None):
        self.log_lines.append(message)


def _install_fake_rich_runtime(monkeypatch):
    fake_rich = types.ModuleType("rich")
    fake_console = types.ModuleType("rich.console")
    fake_panel = types.ModuleType("rich.panel")
    fake_progress = types.ModuleType("rich.progress")
    fake_table = types.ModuleType("rich.table")

    class FakeConsole:
        def __init__(self, file=None, **kwargs):
            self.file = file
            self.is_terminal = True
            self.lines = []
            self.kwargs = kwargs

        def print(self, message, **kwargs):
            self.lines.append((message, kwargs))

        def log(self, message, **kwargs):
            self.lines.append((message, kwargs))

    class FakeProgress:
        def __init__(self, *args, **kwargs):
            self.tasks = {}
            self.next_task_id = 1
            self.console = kwargs.get("console")
            self.started = False

        def start(self):
            self.started = True

        def stop(self):
            self.started = False

        def add_task(self, description, total=None, completed=0, visible=True):
            task_id = self.next_task_id
            self.next_task_id += 1
            self.tasks[task_id] = {
                "description": description,
                "total": total,
                "completed": completed,
                "visible": visible,
            }
            return task_id

        def update(self, task_id, **kwargs):
            self.tasks[task_id].update(kwargs)

        def remove_task(self, task_id):
            self.tasks.pop(task_id, None)

        def refresh(self):
            return None

        def advance(self, task_id, advance=1):
            completed = self.tasks[task_id]["completed"] if "completed" in self.tasks[task_id] else 0
            self.tasks[task_id]["completed"] = completed + advance

        def print(self, *args, **kwargs):
            if self.console is not None:
                self.console.print(*args, **kwargs)

    class FakeTable:
        def __init__(self):
            self.rows = []

        @classmethod
        def grid(cls, padding=(0, 2)):
            return cls()

        def add_column(self, *args, **kwargs):
            return None

        def add_row(self, *args):
            self.rows.append(args)

    class FakePanel:
        @classmethod
        def fit(cls, table, title=None, border_style=None):
            return {
                "table": table,
                "title": title,
                "border_style": border_style,
            }

    fake_console.Console = FakeConsole
    fake_panel.Panel = FakePanel
    fake_progress.Progress = FakeProgress
    fake_progress.BarColumn = lambda *args, **kwargs: None
    fake_progress.MofNCompleteColumn = lambda *args, **kwargs: None
    fake_progress.SpinnerColumn = lambda *args, **kwargs: None
    fake_progress.TaskProgressColumn = lambda *args, **kwargs: None
    fake_progress.TextColumn = lambda *args, **kwargs: None
    fake_progress.TimeElapsedColumn = lambda *args, **kwargs: None
    fake_progress.TimeRemainingColumn = lambda *args, **kwargs: None
    fake_table.Table = FakeTable
    fake_rich.console = fake_console
    fake_rich.panel = fake_panel
    fake_rich.progress = fake_progress
    fake_rich.table = fake_table
    monkeypatch.setitem(sys.modules, "rich", fake_rich)
    monkeypatch.setitem(sys.modules, "rich.console", fake_console)
    monkeypatch.setitem(sys.modules, "rich.panel", fake_panel)
    monkeypatch.setitem(sys.modules, "rich.progress", fake_progress)
    monkeypatch.setitem(sys.modules, "rich.table", fake_table)
    return FakeConsole, FakeProgress


def test_cli_main_installs_progress_reporter_only_during_pipeline_run(monkeypatch, tmp_path: Path):
    import slide2vec.cli as cli
    import slide2vec.progress as progress

    reporter = RecordingReporter()
    observed = {}

    class FakePipeline:
        def run(self, **kwargs):
            observed["kwargs"] = kwargs
            observed["reporter"] = progress.get_progress_reporter()
            return "ok"

    class FakeParser:
        def parse_args(self, argv=None):
            return SimpleNamespace(tiling_only=False)

        def parse_known_args(self, argv=None):
            return self.parse_args(argv), []

    monkeypatch.setattr(cli, "get_args_parser", lambda add_help=True: FakeParser())
    monkeypatch.setattr(
        cli,
        "build_model_and_pipeline",
        lambda args: (FakePipeline(), SimpleNamespace(csv="/tmp/slides.csv", output_dir="/tmp/output")),
    )
    monkeypatch.setattr(cli, "create_cli_progress_reporter", lambda **kwargs: reporter)

    result = cli.main([])

    assert result == "ok"
    assert observed["kwargs"] == {"manifest_path": "/tmp/slides.csv", "tiling_only": False}
    assert observed["reporter"] is reporter
    assert isinstance(progress.get_progress_reporter(), progress.NullProgressReporter)


def test_run_pipeline_emits_local_progress_events_in_order(monkeypatch, tmp_path: Path):
    import slide2vec.inference as inference
    import slide2vec.progress as progress

    slide = SimpleNamespace(
        sample_id="slide-a",
        image_path=Path("/tmp/slide-a.svs"),
        mask_path=None,
        spacing_at_level_0=None,
    )
    tiling_result = SimpleNamespace(
        x=np.array([0, 1]),
        y=np.array([2, 3]),
        tile_size_lv0=224,
    )
    reporter = RecordingReporter()

    monkeypatch.setattr(
        tiling_pipeline,
        "prepare_tiled_slides",
        lambda *args, **kwargs: ([slide], [tiling_result], tmp_path / "process_list.csv"),
    )
    monkeypatch.setattr(
        embedding_pipeline,
        "compute_tile_embeddings_for_slide",
        lambda *args, **kwargs: np.zeros((2, 4), dtype=np.float32),
    )
    monkeypatch.setattr(
        embedding_pipeline,
        "aggregate_tile_embeddings_for_slide",
        lambda *args, **kwargs: (np.zeros((8,), dtype=np.float32), None),
    )
    monkeypatch.setattr(
        persist_callbacks,
        "build_incremental_persist_callback",
        lambda **kwargs: (None, [], []),
    )
    def _emit_tiling_summary(*args, **kwargs):
        progress.emit_progress(
            "tiling.summary",
            total=1,
            completed=1,
            failed=0,
            pending=0,
            discovered_tiles=2,
        )
    monkeypatch.setattr(
        artifacts_collect,
        "collect_pipeline_artifacts",
        lambda *args, **kwargs: (["tile-artifact"], [], ["slide-artifact"]),
    )
    monkeypatch.setattr(persistence, "update_process_list_after_embedding", lambda *args, **kwargs: None)
    monkeypatch.setattr(process_list, "emit_tiling_summary", _emit_tiling_summary)

    model = SimpleNamespace(
        name="prov-gigapath",
        level="slide",
        _requested_device="cpu",
        _declare_encoder_input=_noop_declare_encoder_input,
        _load_backend=lambda: SimpleNamespace(),
    )

    with progress.activate_progress_reporter(reporter):
        result = inference.run_pipeline(
            model,
            slides=[slide],
            preprocessing=DEFAULT_PREPROCESSING,
            execution=inference.ExecutionOptions(output_dir=tmp_path, num_gpus=1, save_tile_embeddings=True),
        )

    kinds = [event.kind for event in reporter.events]

    assert result.tile_artifacts == ["tile-artifact"]
    assert result.slide_artifacts == ["slide-artifact"]
    assert kinds == [
        "run.started",
        "tiling.started",
        "tiling.summary",
        "embedding.started",
        "embedding.slide.started",
        "aggregation.started",
        "aggregation.finished",
        "embedding.slide.finished",
        "embedding.finished",
        "run.finished",
    ]


def test_distributed_embedding_stage_finishes_assignment_before_embedding_starts(
    monkeypatch, tmp_path: Path
):
    import slide2vec.inference as inference
    import slide2vec.progress as progress

    reporter = RecordingReporter()

    def _fake_run_torchrun_worker(*args, **kwargs):
        progress.emit_progress(
            "embedding.slide.started",
            sample_id="slide-a",
            total_tiles=5,
            progress_label="cuda:0",
        )

    monkeypatch.setattr(distributed_stage, "run_torchrun_worker", _fake_run_torchrun_worker)
    monkeypatch.setattr(distributed_stage, "reset_progress_event_logs", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        distributed_stage,
        "build_pipeline_worker_request_payload",
        lambda *args, **kwargs: {},
    )

    model = SimpleNamespace(name="prism", level="slide", _requested_device="cuda:0")

    with progress.activate_progress_reporter(reporter):
        distributed_stage.run_distributed_embedding_stage(
            model,
            successful_slides=[
                SimpleNamespace(sample_id="slide-a"),
                SimpleNamespace(sample_id="slide-b"),
            ],
            preprocessing=DEFAULT_PREPROCESSING,
            execution=inference.ExecutionOptions(output_dir=tmp_path, num_gpus=2, save_tile_embeddings=True),
            output_dir=tmp_path,
        )

    kinds = [event.kind for event in reporter.events]
    assert kinds.count("embedding.assignment.started") == 1
    assert kinds.count("embedding.assignment.finished") == 1
    assert kinds.count("embedding.slide.started") == 1


def test_plain_text_reporter_surfaces_empty_masks_only_when_present():
    import slide2vec.progress as progress

    reporter = progress.PlainTextCliProgressReporter(stream=io.StringIO())

    # Zero (or missing) empty_masks leaves the existing lines untouched.
    assert (
        reporter._format_line(
            "tissue.finished",
            {"total": 3, "completed": 3, "failed": 0, "empty_masks": 0},
        )
        == "Tissue resolution finished: 3/3 complete, 0 failed"
    )
    # A non-zero count is surfaced across tissue + tiling lines.
    assert (
        reporter._format_line(
            "tissue.progress",
            {"total": 3, "completed": 2, "failed": 0, "empty_masks": 1},
        )
        == "Tissue resolution: 2/3 complete, 0 failed, empty_masks=1"
    )
    assert (
        reporter._format_line(
            "tissue.finished",
            {"total": 3, "completed": 3, "failed": 0, "empty_masks": 2},
        )
        == "Tissue resolution finished: 3/3 complete, 0 failed, empty_masks=2"
    )
    assert (
        reporter._format_line(
            "tiling.finished",
            {
                "total": 3,
                "completed": 3,
                "failed": 0,
                "discovered_tiles": 12,
                "empty_masks": 2,
            },
        )
        == "Tiling finished: 3/3 complete, 0 failed, 12 tiles, empty_masks=2"
    )


def test_run_forward_pass_reports_processed_tile_counts():
    torch = pytest.importorskip("torch")
    import slide2vec.inference as inference
    import slide2vec.progress as progress

    reporter = RecordingReporter()

    class FakeModel:
        def encode_tiles(self, image):
            batch_size = image.shape[0]
            return torch.ones((batch_size, 3), dtype=torch.float32)

    dataloader = [
        (torch.tensor([0, 1]), torch.ones((2, 3, 4, 4), dtype=torch.float32)),
        (torch.tensor([2, 3]), torch.ones((2, 3, 4, 4), dtype=torch.float32)),
        (torch.tensor([4]), torch.ones((1, 3, 4, 4), dtype=torch.float32)),
    ]
    loaded = SimpleNamespace(device="cpu", feature_dim=3, model=FakeModel(), transforms=lambda image: image)

    with progress.activate_progress_reporter(reporter):
        indices, outputs = batching.run_forward_pass(
            dataloader,
            loaded,
            nullcontext(),
            sample_id="slide-a",
            total_items=5,
            unit_label="tile",
        )

    assert torch.equal(indices, torch.tensor([0, 1, 2, 3, 4]))
    assert outputs.shape == (5, 3)
    payloads = [event.payload for event in reporter.events if event.kind == "embedding.tile.progress"]
    assert [payload["processed"] for payload in payloads] == [2, 4, 5]
    assert all(payload["total"] == 5 for payload in payloads)
    assert all(payload["sample_id"] == "slide-a" for payload in payloads)


def test_run_forward_pass_emits_batch_timing_events():
    torch = pytest.importorskip("torch")
    import slide2vec.progress as progress

    reporter = RecordingReporter()

    class FakeModel:
        def encode_tiles(self, image):
            return torch.ones((image.shape[0], 3), dtype=torch.float32)

    dataloader = [
        (torch.tensor([0, 1]), torch.ones((2, 3, 4, 4), dtype=torch.float32)),
        (torch.tensor([2]), torch.ones((1, 3, 4, 4), dtype=torch.float32)),
    ]
    loaded = SimpleNamespace(device="cpu", feature_dim=3, model=FakeModel(), transforms=lambda image: image)

    with progress.activate_progress_reporter(reporter):
        batching.run_forward_pass(
            dataloader,
            loaded,
            nullcontext(),
            sample_id="slide-a",
            total_items=3,
            unit_label="tile",
        )

    timing_payloads = [event.payload for event in reporter.events if event.kind == "embedding.batch.timing"]
    assert [(payload["sample_id"], payload["batch_size"]) for payload in timing_payloads] == [
        ("slide-a", 2),
        ("slide-a", 1),
    ]


def test_run_forward_pass_prefers_tile_encoder_when_present():
    torch = pytest.importorskip("torch")
    import slide2vec.inference as inference
    import slide2vec.progress as progress

    reporter = RecordingReporter()

    class SlideModel:
        def __init__(self):
            self.tile_encoder = TileEncoder()

        def encode_tiles(self, image):
            return self.tile_encoder.encode_tiles(image)

    class TileEncoder:
        def encode_tiles(self, image):
            batch_size = image.shape[0]
            return torch.full((batch_size, 3), 7.0, dtype=torch.float32)

    dataloader = [
        (torch.tensor([0, 1]), torch.ones((2, 3, 4, 4), dtype=torch.float32)),
        (torch.tensor([2]), torch.ones((1, 3, 4, 4), dtype=torch.float32)),
    ]
    loaded = SimpleNamespace(
        device="cpu",
        feature_dim=1280,
        tile_feature_dim=3,
        model=SlideModel(),
        transforms=lambda image: image,
    )

    with progress.activate_progress_reporter(reporter):
        indices, outputs = batching.run_forward_pass(
            dataloader,
            loaded,
            nullcontext(),
            sample_id="slide-a",
            total_items=3,
            unit_label="tile",
        )

    assert torch.equal(indices, torch.tensor([0, 1, 2]))
    assert outputs.shape == (3, 3)
    assert torch.all(outputs == 7.0)


def test_read_tiling_progress_snapshot_summarizes_process_list(tmp_path: Path):
    import slide2vec.progress as progress

    process_list_path = tmp_path / "process_list.csv"
    df = pd.DataFrame(
        [
            {"sample_id": "a", "tiling_status": "success", "num_tiles": 10, "error": None},
            {"sample_id": "b", "tiling_status": "failed", "num_tiles": 0, "error": "boom"},
            {"sample_id": "c", "tiling_status": "tbp", "num_tiles": np.nan, "error": None},
        ]
    )
    df.to_csv(process_list_path, index=False)

    snapshot = progress.read_tiling_progress_snapshot(process_list_path, expected_total=3)

    assert snapshot.total == 3
    assert snapshot.completed == 1
    assert snapshot.failed == 1
    assert snapshot.pending == 1
    assert snapshot.discovered_tiles == 10


def test_read_tiling_progress_snapshot_ignores_transient_empty_process_list(tmp_path: Path):
    import slide2vec.progress as progress

    process_list_path = tmp_path / "process_list.csv"
    process_list_path.write_text("", encoding="utf-8")

    assert progress.read_tiling_progress_snapshot(process_list_path, expected_total=3) is None


def test_build_direct_embed_worker_request_payload_includes_progress_events_path(tmp_path: Path):
    import slide2vec.inference as inference

    payload = distributed_stage.build_direct_embed_worker_request_payload(
        model=SimpleNamespace(
            name="virchow2",
            level="tile",
            _output_variant="cls",
            allow_non_recommended_settings=True,
        ),
        preprocessing=DEFAULT_PREPROCESSING,
        execution=inference.ExecutionOptions(output_dir=tmp_path),
        coordination_dir=tmp_path / "coord",
        strategy="slide_shard",
        work_unit=None,
        assignments={0: ["slide-a"]},
        progress_events_path=tmp_path / "logs" / "direct.progress.jsonl",
    )

    assert payload["progress_events_path"] == str(tmp_path / "logs" / "direct.progress.jsonl")
    assert payload["model"]["allow_non_recommended_settings"] is True


def test_run_torchrun_worker_streams_progress_events_before_process_exit(monkeypatch, tmp_path: Path):
    import slide2vec.inference as inference
    import slide2vec.progress as progress

    request_path = tmp_path / "request.json"
    request_path.write_text("{}", encoding="utf-8")
    progress_events_path = tmp_path / "logs" / "worker.progress.jsonl"
    progress_events_path.parent.mkdir(parents=True, exist_ok=True)
    reporter = RecordingReporter()

    class FakePopen:
        def __init__(self, *args, **kwargs):
            self.stdout = io.StringIO("worker stdout\n")
            self.stderr = io.StringIO("")
            self._poll_calls = 0
            self.returncode = None

        def poll(self):
            self._poll_calls += 1
            if self._poll_calls == 1:
                return None
            if self._poll_calls == 2:
                with progress_events_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "kind": "embedding.slide.started",
                                "payload": {"sample_id": "slide-a", "total_tiles": 5},
                            }
                        )
                        + "\n"
                    )
                return None
            self.returncode = 0
            return 0

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    monkeypatch.setattr(distributed.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(distributed.time, "sleep", lambda _seconds: None)

    with progress.activate_progress_reporter(reporter):
        distributed.run_torchrun_worker(
            module="slide2vec.distributed.direct_embed_worker",
            num_gpus=2,
            output_dir=tmp_path,
            request_path=request_path,
            failure_title="boom",
            progress_events_path=progress_events_path,
            popen_factory=FakePopen,
        )

    assert [event.kind for event in reporter.events] == ["embedding.slide.started"]


def test_run_torchrun_worker_uses_standalone_rendezvous(monkeypatch, tmp_path: Path):
    import slide2vec.inference as inference

    request_path = tmp_path / "request.json"
    request_path.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    observed = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            observed["command"] = command
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            self._returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(distributed.time, "sleep", lambda _seconds: None)

    distributed.run_torchrun_worker(
        module="slide2vec.distributed.direct_embed_worker",
        num_gpus=2,
        output_dir=output_dir,
        request_path=request_path,
        failure_title="boom",
        popen_factory=FakePopen,
    )

    command = observed["command"]
    assert "--standalone" in command
    assert "--master_port" not in " ".join(command)
    assert "--rdzv-endpoint" not in " ".join(command)


def test_run_torchrun_worker_starts_new_session(monkeypatch, tmp_path: Path):
    # The agent must run in its own session so terminate_process_group can reap
    # the agent and every worker it spawns with a single killpg.
    request_path = tmp_path / "request.json"
    request_path.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    observed = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            observed["kwargs"] = kwargs
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(distributed.time, "sleep", lambda _seconds: None)

    distributed.run_torchrun_worker(
        module="slide2vec.distributed.direct_embed_worker",
        num_gpus=2,
        output_dir=output_dir,
        request_path=request_path,
        failure_title="boom",
        popen_factory=FakePopen,
    )

    assert observed["kwargs"].get("start_new_session") is True


def test_terminate_process_group_reaps_whole_group():
    # A real grandchild in the same session must die when we tear down the group.
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "time.sleep(60)",
        ],
        start_new_session=True,
    )
    import os

    pgid = os.getpgid(parent.pid)
    distributed.terminate_process_group(parent, grace_seconds=5.0)
    assert parent.poll() is not None
    # The whole group is gone: signalling it with 0 must raise.
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)


def test_reset_progress_event_logs_is_idempotent(tmp_path: Path):
    import slide2vec.runtime.distributed as distributed

    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text("stale\n", encoding="utf-8")

    distributed.reset_progress_event_logs(progress_path)
    distributed.reset_progress_event_logs(progress_path)

    assert not progress_path.exists()


def test_rich_reporter_collapses_multi_gpu_model_loading_into_one_task(monkeypatch):
    import slide2vec.progress as progress

    FakeConsole, _FakeProgress = _install_fake_rich_runtime(monkeypatch)
    console = FakeConsole()
    reporter = progress.RichCliProgressReporter(console=console)

    reporter.emit(progress.ProgressEvent(kind="model.loading", payload={"model_name": "h0-mini"}))
    reporter.emit(progress.ProgressEvent(kind="model.loading", payload={"model_name": "h0-mini"}))

    assert len(reporter.progress.tasks) == 1

    reporter.emit(
        progress.ProgressEvent(
            kind="model.ready",
            payload={"model_name": "h0-mini", "device": "cuda:0"},
        )
    )

    assert len(reporter.progress.tasks) == 1

    reporter.emit(
        progress.ProgressEvent(
            kind="model.ready",
            payload={"model_name": "h0-mini", "device": "cuda:1"},
        )
    )

    assert reporter.progress.tasks == {}
    assert len(console.lines) == 1


def test_rich_reporter_emits_tissue_progress_lines(monkeypatch):
    import slide2vec.progress as progress

    FakeConsole, _FakeProgress = _install_fake_rich_runtime(monkeypatch)
    console = FakeConsole()
    reporter = progress.RichCliProgressReporter(console=console)

    reporter.emit(progress.ProgressEvent(kind="tissue.started", payload={"total": 3}))
    assert reporter.progress.tasks[1]["description"] == "Resolving tissue masks"
    assert reporter.progress.tasks[1]["total"] == 3
    reporter.emit(
        progress.ProgressEvent(
            kind="tissue.progress",
            payload={"total": 3, "completed": 2, "failed": 1},
        )
    )
    assert reporter.progress.tasks[1]["completed"] == 3
    assert reporter.progress.tasks[1]["description"] == "Resolving tissue masks (2/3 resolved)"
    reporter.emit(
        progress.ProgressEvent(
            kind="tissue.finished",
            payload={"total": 3, "completed": 3, "failed": 0},
        )
    )

    assert reporter.progress.tasks == {}
    assert [line[0] for line in console.lines] == [
        "Resolving tissue masks (3 total)...",
        "Tissue resolution finished: 3/3 complete, 0 failed",
    ]


def test_rich_reporter_defers_tiling_bar_until_progress(monkeypatch):
    import slide2vec.progress as progress

    FakeConsole, FakeProgress = _install_fake_rich_runtime(monkeypatch)
    console = FakeConsole()
    reporter = progress.RichCliProgressReporter(console=console)

    assert reporter.progress.started is False
    reporter.emit(progress.ProgressEvent(kind="tiling.started", payload={"slide_count": 8}))
    assert reporter.progress.started is True
    assert reporter.progress.tasks[1]["description"] == "Tiling slides"
    assert reporter.progress.tasks[1]["total"] == 8
    assert [line[0] for line in console.lines] == ["Tiling slides (8 total)..."]

    reporter.emit(
        progress.ProgressEvent(
            kind="backend.selected",
            payload={
                "sample_id": "slide-a",
                "backend": "cucim",
                "reason": "selected cuCIM for auto backend",
            },
        )
    )
    assert [line[0] for line in console.lines] == [
        "Tiling slides (8 total)...",
        "[backend] slide-a: selected cuCIM for auto backend",
    ]

    reporter.emit(progress.ProgressEvent(kind="tissue.finished", payload={"total": 8, "completed": 8, "failed": 0}))
    assert reporter.progress.tasks[1]["total"] == 8
    assert reporter.progress.tasks[1]["description"] == "Tiling slides"

    reporter.emit(
        progress.ProgressEvent(
            kind="tiling.progress",
            payload={
                "total": 8,
                "completed": 1,
                "failed": 0,
                "pending": 7,
                "discovered_tiles": 42,
            },
        )
    )
    assert reporter.progress.tasks[1]["description"] == "Tiling slides (1/8 resolved)"

    reporter.emit(
        progress.ProgressEvent(
            kind="tiling.finished",
            payload={
                "total": 8,
                "completed": 8,
                "failed": 0,
                "pending": 0,
                "discovered_tiles": 42,
            },
        )
    )
    assert 1 not in reporter.progress.tasks

    reporter.emit(
        progress.ProgressEvent(
            kind="tiling.summary",
            payload={
                "total": 8,
                "completed": 8,
                "failed": 0,
                "pending": 0,
                "discovered_tiles": 42,
            },
        )
    )
    assert console.lines[-1][0]["title"] == "Tiling Summary"

    reporter.emit(progress.ProgressEvent(kind="preview.started", payload={"total": 3}))
    assert reporter.progress.tasks[2]["description"] == "Generating previews"
    assert reporter.progress.tasks[2]["total"] == 3
    reporter.emit(
        progress.ProgressEvent(
            kind="preview.progress",
            payload={"total": 3, "completed": 1, "failed": 0, "pending": 2},
        )
    )
    assert reporter.progress.tasks[2]["description"] == "Generating previews (1/3 rendered)"
    reporter.emit(
        progress.ProgressEvent(
            kind="preview.finished",
            payload={"total": 3, "completed": 3, "failed": 0, "pending": 0},
        )
    )
    assert 2 not in reporter.progress.tasks


def test_rich_reporter_updates_embedding_total_for_resume_skips(monkeypatch):
    import slide2vec.progress as progress

    FakeConsole, _FakeProgress = _install_fake_rich_runtime(monkeypatch)
    console = FakeConsole()
    reporter = progress.RichCliProgressReporter(console=console)

    reporter.emit(progress.ProgressEvent(kind="embedding.started", payload={"slide_count": 10}))
    reporter.emit(
        progress.ProgressEvent(
            kind="embedding.resume",
            payload={
                "total_slide_count": 10,
                "pending_slide_count": 8,
                "skipped_slide_count": 2,
            },
        )
    )

    assert reporter.progress.tasks[1]["total"] == 8
    assert reporter.progress.tasks[1]["completed"] == 0
    assert reporter.progress.tasks[1]["description"] == "Embedding slides (8 pending, 2 skipped)"
    assert [line[0] for line in console.lines] == [
        "Resume: skipped 2 already processed slide(s); 8/10 pending"
    ]


def test_rich_reporter_emits_backend_selected_via_console_print(monkeypatch):
    import slide2vec.progress as progress

    FakeConsole, _FakeProgress = _install_fake_rich_runtime(monkeypatch)
    console = FakeConsole()
    reporter = progress.RichCliProgressReporter(console=console)

    def _fail_if_used(*args, **kwargs):
        raise AssertionError("backend.selected should not go through Progress.print")

    reporter.progress.print = _fail_if_used

    reporter.emit(
        progress.ProgressEvent(
            kind="backend.selected",
            payload={
                "sample_id": "slide-a",
                "backend": "cucim",
                "reason": "selected cuCIM for auto backend",
            },
        )
    )

    assert [line[0] for line in console.lines] == [
        "[backend] slide-a: selected cuCIM for auto backend"
    ]


def test_rich_reporter_emits_mask_backend_selected_via_console_print(monkeypatch):
    import slide2vec.progress as progress

    FakeConsole, _FakeProgress = _install_fake_rich_runtime(monkeypatch)
    console = FakeConsole()
    reporter = progress.RichCliProgressReporter(console=console)

    def _fail_if_used(*args, **kwargs):
        raise AssertionError("mask_backend.selected should not go through Progress.print")

    reporter.progress.print = _fail_if_used

    reporter.emit(
        progress.ProgressEvent(
            kind="mask_backend.selected",
            payload={
                "sample_id": "slide-a",
                "mask_path": "/data/slide-a-mask.tif",
                "backend": "openslide",
                "reason": "selected openslide for auto mask backend",
            },
        )
    )

    assert [line[0] for line in console.lines] == [
        "[mask backend] slide-a (/data/slide-a-mask.tif): selected openslide for auto mask backend"
    ]


def test_progress_bridge_forwards_mask_backend_selected_and_drops_unbridged_kinds():
    import slide2vec.progress as progress
    from slide2vec.runtime.progress_bridge import _Hs2pProgressBridge

    captured = []

    class _Capture:
        def emit(self, event):
            captured.append((event.kind, dict(event.payload)))

    bridge = _Hs2pProgressBridge(_Capture())

    mask_payload = {"sample_id": "slide-a", "mask_path": "/m.tif", "backend": "openslide"}
    bridge.emit(progress.ProgressEvent(kind="mask_backend.selected", payload=mask_payload))
    # A kind slide2vec does not bridge (e.g. an hs2p run-level event) is dropped.
    bridge.emit(progress.ProgressEvent(kind="run.started", payload={"x": 1}))

    assert captured == [("mask_backend.selected", mask_payload)]


def test_jsonl_progress_reporter_tags_worker_events_with_gpu_label(tmp_path: Path):
    import slide2vec.progress as progress

    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    reporter = progress.JsonlProgressReporter(
        progress_path,
        rank=1,
        progress_label="cuda:1",
    )
    reporter.emit(
        progress.ProgressEvent(
            kind="embedding.slide.started",
            payload={"sample_id": "slide-b", "total_tiles": 8},
        )
    )
    reporter.close()

    events, _offsets = progress.read_progress_events(progress_path)

    assert [event.kind for event in events] == ["embedding.slide.started"]
    assert events[0].payload["progress_label"] == "cuda:1"


def _emit_embedding_batch(reporter, *, sample_id: str, batch_index: int, processed: int, total: int) -> None:
    """Emit the two events one embedding batch produces, as ``runtime/batching.py`` does."""
    import slide2vec.progress as progress

    reporter.emit(
        progress.ProgressEvent(
            kind="embedding.batch.timing",
            payload={"sample_id": sample_id, "batch_index": batch_index, "batch_size": 16},
        )
    )
    reporter.emit(
        progress.ProgressEvent(
            kind="embedding.tile.progress",
            payload={"sample_id": sample_id, "processed": processed, "total": total},
        )
    )


def _written_events(path: Path):
    import slide2vec.progress as progress

    events, _offsets = progress.read_progress_events(path)
    return events


@pytest.mark.parametrize("kwargs", [{}, {"min_interval_s": None}], ids=["default", "explicit-none"])
def test_jsonl_progress_reporter_without_interval_writes_every_batch_event(tmp_path: Path, kwargs):
    import slide2vec.progress as progress

    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    reporter = progress.JsonlProgressReporter(progress_path, **kwargs)
    for batch_index in range(1, 201):
        _emit_embedding_batch(
            reporter, sample_id="slide-a", batch_index=batch_index, processed=batch_index * 16, total=3200
        )
    reporter.close()

    kinds = [event.kind for event in _written_events(progress_path)]

    assert kinds.count("embedding.batch.timing") == 200
    assert kinds.count("embedding.tile.progress") == 200


class _ManualClock:
    """A monotonic clock the test advances by hand, in whole milliseconds."""

    def __init__(self) -> None:
        self.ms = 0

    def __call__(self) -> float:
        return self.ms / 1000


def test_jsonl_progress_reporter_interval_bounds_batch_events_by_elapsed_time(tmp_path: Path):
    import slide2vec.progress as progress

    clock = _ManualClock()
    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    reporter = progress.JsonlProgressReporter(progress_path, min_interval_s=1.0, clock=clock)
    # 1000 batches, one every 10 ms: the first 10 s (t = 0.00 .. 9.99 s) of a long slide.
    for batch_index in range(1, 1001):
        _emit_embedding_batch(
            reporter, sample_id="slide-a", batch_index=batch_index, processed=batch_index * 16, total=1_000_000
        )
        clock.ms += 10
    reporter.close()

    events = _written_events(progress_path)
    timing = [event for event in events if event.kind == "embedding.batch.timing"]
    tile_progress = [event for event in events if event.kind == "embedding.tile.progress"]

    # One per elapsed second (t = 0, 1, ..., 9), not one per batch.
    assert [event.payload["batch_index"] for event in timing] == [1, 101, 201, 301, 401, 501, 601, 701, 801, 901]
    assert [event.payload["processed"] for event in tile_progress] == [
        16, 1616, 3216, 4816, 6416, 8016, 9616, 11216, 12816, 14416
    ]


def test_jsonl_progress_reporter_interval_always_writes_each_slides_final_tile_progress(tmp_path: Path):
    import slide2vec.progress as progress

    clock = _ManualClock()
    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    reporter = progress.JsonlProgressReporter(progress_path, min_interval_s=1.0, clock=clock)
    # Two short slides, 3 batches each, all inside the first interval (the clock never moves).
    for sample_id in ("slide-a", "slide-b"):
        for batch_index in range(1, 4):
            _emit_embedding_batch(
                reporter, sample_id=sample_id, batch_index=batch_index, processed=batch_index * 16, total=48
            )
    reporter.close()

    tile_progress = [
        (event.payload["sample_id"], event.payload["processed"])
        for event in _written_events(progress_path)
        if event.kind == "embedding.tile.progress"
    ]

    assert tile_progress == [("slide-a", 16), ("slide-a", 48), ("slide-b", 48)]


@pytest.mark.parametrize(
    "kind",
    [
        "dense.batch.finished",
        "images.batch.finished",
        "dense.images.batch.finished",
        "embedding.slide.started",
        "embedding.slide.finished",
    ],
)
def test_jsonl_progress_reporter_interval_never_drops_other_kinds(tmp_path: Path, kind: str):
    import slide2vec.progress as progress

    clock = _ManualClock()
    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    reporter = progress.JsonlProgressReporter(progress_path, min_interval_s=1.0, clock=clock)
    # Increment-carrying events a consumer sums: every one must land, even inside one interval.
    for _ in range(50):
        reporter.emit(progress.ProgressEvent(kind=kind, payload={"rank": 0, "images": 4}))
    reporter.close()

    assert [event.kind for event in _written_events(progress_path)] == [kind] * 50


class _FlakyDiskHandle:
    """Wraps a real file; while ``full`` is set, ``fail_on`` raises like a full disk."""

    def __init__(self, handle, *, fail_on: str) -> None:
        self._handle = handle
        self.fail_on = fail_on
        self.full = False

    def _maybe_fail(self, operation: str) -> None:
        if self.full and self.fail_on == operation:
            raise OSError(28, "No space left on device")

    def write(self, text: str) -> int:
        self._maybe_fail("write")
        return self._handle.write(text)

    def flush(self) -> None:
        self._maybe_fail("flush")
        self._handle.flush()

    def close(self) -> None:
        self._maybe_fail("close")
        self._handle.close()


def _open_reporter_on_flaky_disk(monkeypatch, progress_path: Path, *, fail_on: str):
    """Build a ``JsonlProgressReporter`` whose file sits on a disk the test can fill."""
    import slide2vec.progress as progress

    disks = []
    real_open = Path.open

    def open_on_flaky_disk(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self != progress_path:
            return handle
        disks.append(_FlakyDiskHandle(handle, fail_on=fail_on))
        return disks[-1]

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_on_flaky_disk)
        reporter = progress.JsonlProgressReporter(progress_path)
    (disk,) = disks
    return reporter, disk


@pytest.mark.parametrize(
    ("fail_on", "expected_written"),
    [
        ("write", ["before"]),
        # A failing flush comes after the line reached the file.
        ("flush", ["before", "first-failure"]),
    ],
)
def test_jsonl_progress_reporter_write_error_warns_once_and_stops_writing(
    tmp_path: Path, monkeypatch, caplog, fail_on: str, expected_written: list[str]
):
    import logging

    import slide2vec.progress as progress

    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    reporter, disk = _open_reporter_on_flaky_disk(monkeypatch, progress_path, fail_on=fail_on)

    def slide_started(sample_id: str):
        return progress.ProgressEvent(kind="embedding.slide.started", payload={"sample_id": sample_id})

    with caplog.at_level(logging.WARNING, logger="slide2vec.progress"):
        reporter.emit(slide_started("before"))
        disk.full = True
        reporter.emit(slide_started("first-failure"))
        reporter.emit(slide_started("second-failure"))
        disk.full = False
        reporter.emit(slide_started("after-recovery"))
        reporter.close()

    assert [event.payload["sample_id"] for event in _written_events(progress_path)] == expected_written
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert str(progress_path) in warnings[0].getMessage()
    assert "No space left on device" in warnings[0].getMessage()


def test_jsonl_progress_reporter_close_error_does_not_raise(tmp_path: Path, monkeypatch, caplog):
    import logging

    import slide2vec.progress as progress

    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    reporter, disk = _open_reporter_on_flaky_disk(monkeypatch, progress_path, fail_on="close")
    reporter.emit(progress.ProgressEvent(kind="embedding.slide.started", payload={"sample_id": "slide-a"}))
    disk.full = True

    with caplog.at_level(logging.WARNING, logger="slide2vec.progress"):
        reporter.close()

    assert [event.payload["sample_id"] for event in _written_events(progress_path)] == ["slide-a"]
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert str(progress_path) in warnings[0].getMessage()


def test_worker_progress_context_rate_limits_batch_events_to_one_per_second(tmp_path: Path):
    import slide2vec.progress as progress
    from slide2vec.distributed.worker_entry import WorkerRank, worker_progress_context

    rank = WorkerRank(global_rank=1, world_size=2, local_rank=1, device_ordinal=1)
    request = {"progress_events_path": str(tmp_path / "logs" / "worker.progress.jsonl")}

    with worker_progress_context(request, rank=rank):
        reporter = progress.get_progress_reporter()

    assert isinstance(reporter, progress.JsonlProgressReporter)
    assert reporter.min_interval_s == 1.0


def test_read_progress_events_ignores_trailing_partial_jsonl_line(tmp_path: Path):
    import slide2vec.progress as progress

    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(
        '{"kind":"embedding.started","payload":{"slide_count":2},"timestamp":1}\n'
        '{"kind":"embedding.slide.started","payload":{"sample_id":"slide-b","total_tiles":8}',
        encoding="utf-8",
    )

    events, offsets = progress.read_progress_events(progress_path)

    assert [event.kind for event in events] == ["embedding.started"]
    assert offsets[progress_path] == len(
        '{"kind":"embedding.started","payload":{"slide_count":2},"timestamp":1}\n'
    )

    progress_path.write_text(
        '{"kind":"embedding.started","payload":{"slide_count":2},"timestamp":1}\n'
        '{"kind":"embedding.slide.started","payload":{"sample_id":"slide-b","total_tiles":8},"timestamp":2}\n',
        encoding="utf-8",
    )

    events, offsets = progress.read_progress_events(progress_path, offsets=offsets)

    assert [event.kind for event in events] == ["embedding.slide.started"]
    assert events[0].payload["sample_id"] == "slide-b"
    assert offsets[progress_path] == progress_path.stat().st_size


def test_read_progress_events_ignores_file_disappearing_between_exists_and_open(
    tmp_path: Path,
    monkeypatch,
):
    import slide2vec.progress as progress

    progress_path = tmp_path / "logs" / "worker.progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(
        '{"kind":"embedding.started","payload":{"slide_count":2},"timestamp":1}\n',
        encoding="utf-8",
    )

    original_open = progress.Path.open
    calls = {"count": 0}

    def _open(self, *args, **kwargs):
        if self == progress_path and calls["count"] == 0:
            calls["count"] += 1
            raise FileNotFoundError
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(progress.Path, "open", _open, raising=False)

    events, offsets = progress.read_progress_events(progress_path)

    assert events == []
    assert offsets == {}
    assert calls["count"] == 1


def test_rich_reporter_tracks_multi_gpu_embedding_rows_separately(monkeypatch):
    import slide2vec.progress as progress

    FakeConsole, _FakeProgress = _install_fake_rich_runtime(monkeypatch)
    reporter = progress.RichCliProgressReporter(console=FakeConsole())

    reporter.emit(
        progress.ProgressEvent(
            kind="embedding.slide.started",
            payload={"sample_id": "slide-a", "total_tiles": 5, "progress_label": "cuda:0"},
        )
    )
    reporter.emit(
        progress.ProgressEvent(
            kind="embedding.slide.started",
            payload={"sample_id": "slide-b", "total_tiles": 7, "progress_label": "cuda:1"},
        )
    )

    descriptions = sorted(task["description"] for task in reporter.progress.tasks.values())
    assert descriptions == ["cuda:0: slide-a", "cuda:1: slide-b"]

    reporter.emit(
        progress.ProgressEvent(
            kind="embedding.tile.progress",
            payload={
                "sample_id": "slide-a",
                "processed": 3,
                "total": 5,
                "unit": "tile",
                "progress_label": "cuda:0",
            },
        )
    )

    task_by_description = {
        task["description"]: task for task in reporter.progress.tasks.values()
    }
    assert task_by_description["cuda:0: slide-a"]["completed"] == 3
    assert task_by_description["cuda:1: slide-b"]["completed"] == 0


def test_progress_aware_log_handler_routes_logs_through_active_reporter():
    import logging

    import slide2vec.progress as progress
    import slide2vec.utils.log_utils as log_utils

    reporter = RecordingReporter()
    handler = log_utils._ProgressAwareStreamHandler(stream=io.StringIO())
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger = logging.getLogger("slide2vec.progress-test")
    logger.handlers = []
    logger.propagate = False
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    with progress.activate_progress_reporter(reporter):
        logger.info("hello from logger")

    assert reporter.log_lines == ["INFO hello from logger"]
