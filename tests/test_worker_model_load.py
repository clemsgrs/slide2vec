"""torchrun workers load their encoder on one rank first, then on the rest together.

Loading a ``trust_remote_code`` encoder makes transformers copy the repo's files into its
module cache one by one; a rank that finds the first file reads the others before a sibling
has copied them. So the first rank of a launch loads alone, and the others wait for it.
"""

from __future__ import annotations

import ast
import multiprocessing
import time
from pathlib import Path

import pytest

from slide2vec.distributed import worker_entry
from slide2vec.distributed.worker_entry import load_backend_in_turn

#: Each load lasts this long, so a sibling that is not held back starts during it.
_LOAD_SECONDS = 0.3
_JOIN_TIMEOUT_SECONDS = 30.0


class _LoadLog:
    """Start and end of every worker's backend load, in the order they happened."""

    def __init__(self, ctx, path: Path) -> None:
        self._lock = ctx.Lock()
        self._path = path

    def record(self, kind: str, worker: str) -> int:
        """Append one event; return how many loads had started before it."""
        with self._lock:
            started = sum(1 for event_kind, _ in self.events() if event_kind == "start")
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(f"{kind} {worker}\n")
        return started

    def events(self) -> list[tuple[str, str]]:
        if not self._path.exists():
            return []
        return [tuple(line.split()) for line in self._path.read_text(encoding="utf-8").splitlines()]


class _RecordingModel:
    """Stands in for ``slide2vec.api.Model``: records when its backend load starts and ends."""

    def __init__(self, worker: str, log: _LoadLog, *, later_loads=None, fail_first: bool = False):
        self.worker = worker
        self.log = log
        #: A barrier only the loads after the first can pass, and only all at once.
        self.later_loads = later_loads
        self.fail_first = fail_first

    def _load_backend(self):
        first = self.log.record("start", self.worker) == 0
        time.sleep(_LOAD_SECONDS)
        if first and self.fail_first:
            self.log.record("raise", self.worker)
            raise RuntimeError("first load failed")
        if not first and self.later_loads is not None:
            self.later_loads.wait(timeout=_JOIN_TIMEOUT_SECONDS / 3)
        self.log.record("end", self.worker)
        return f"backend of {self.worker}"


def _worker(worker: str, log: _LoadLog, outcomes: Path, later_loads, fail_first: bool) -> None:
    model = _RecordingModel(worker, log, later_loads=later_loads, fail_first=fail_first)
    try:
        outcome = f"loaded {load_backend_in_turn(model)}"
    except Exception as exc:  # noqa: BLE001 - the outcome is what the test asserts on
        outcome = f"raised {type(exc).__name__}: {exc}"
    (outcomes / worker).write_text(outcome, encoding="utf-8")


def _run_workers(tmp_path: Path, monkeypatch, *, count: int, fail_first: bool = False):
    """Run ``count`` worker processes that load through the helper in one launch dir."""
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs the fork start method")
    ctx = multiprocessing.get_context("fork")
    load_dir = tmp_path / "model-load"
    load_dir.mkdir()
    monkeypatch.setenv(worker_entry.MODEL_LOAD_DIR_ENV, str(load_dir))
    log = _LoadLog(ctx, tmp_path / "events.log")
    outcomes = tmp_path / "outcomes"
    outcomes.mkdir()
    later_loads = None if fail_first else ctx.Barrier(count - 1)
    workers = [
        ctx.Process(target=_worker, args=(f"rank{rank}", log, outcomes, later_loads, fail_first))
        for rank in range(count)
    ]
    for process in workers:
        process.start()
    deadline = time.monotonic() + _JOIN_TIMEOUT_SECONDS
    for process in workers:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    blocked = [process.name for process in workers if process.is_alive()]
    for process in workers:
        if process.is_alive():
            process.kill()
            process.join()
    assert blocked == [], f"workers still blocked after {_JOIN_TIMEOUT_SECONDS}s"
    assert [process.exitcode for process in workers] == [0] * count
    results = {path.name: path.read_text(encoding="utf-8") for path in outcomes.iterdir()}
    return log.events(), results


def test_first_load_ends_before_any_other_starts_then_the_rest_load_together(tmp_path, monkeypatch):
    events, outcomes = _run_workers(tmp_path, monkeypatch, count=4)

    assert outcomes == {f"rank{rank}": f"loaded backend of rank{rank}" for rank in range(4)}
    (first_kind, first), (second_kind, second) = events[:2]
    assert (first_kind, second_kind, second) == ("start", "end", first)
    # The other three loads all start before any of them ends: they are not serialized.
    assert [kind for kind, _ in events[2:]] == ["start"] * 3 + ["end"] * 3


def test_a_failed_first_load_raises_and_the_next_worker_loads_first(tmp_path, monkeypatch):
    events, outcomes = _run_workers(tmp_path, monkeypatch, count=3, fail_first=True)

    failed = events[0][1]
    assert outcomes.pop(failed) == "raised RuntimeError: first load failed"
    assert sorted(outcomes.values()) == sorted(f"loaded backend of {worker}" for worker in outcomes)
    # No sibling is left waiting, and the failed load counts for nothing: the next worker
    # to take the turn loads alone before the last one starts.
    assert [kind for kind, _ in events] == ["start", "raise", "start", "end", "start", "end"]
    assert events[1][1] == failed
    assert events[2][1] == events[3][1] != events[4][1] == events[5][1]


@pytest.mark.parametrize("ending", ["success", "worker failure", "launch failure"])
def test_each_launch_gets_a_new_load_dir_removed_when_it_ends(tmp_path, ending):
    from slide2vec.runtime.distributed import run_torchrun_worker

    seen: list[tuple[Path, list[Path]]] = []

    class _Launch:
        pid = None
        stdout = stderr = None
        returncode = 1 if ending == "worker failure" else 0

        def __init__(self, command, *, env, **kwargs):
            load_dir = Path(env[worker_entry.MODEL_LOAD_DIR_ENV])
            seen.append((load_dir, sorted(load_dir.iterdir())))
            if ending == "launch failure":
                raise OSError("torchrun did not start")

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    for _ in range(2):
        try:
            run_torchrun_worker(
                module="slide2vec.distributed.dense_worker", num_gpus=2, output_dir=tmp_path,
                request_path=tmp_path / "request.json", failure_title="failed",
                popen_factory=_Launch,
            )
        except (RuntimeError, OSError):
            assert ending != "success"

    (first_dir, first_content), (second_dir, second_content) = seen
    assert first_dir != second_dir
    assert first_content == second_content == []
    assert not first_dir.exists() and not second_dir.exists()


def _called_name(node: ast.Call) -> str | None:
    return getattr(node.func, "id", None) or getattr(node.func, "attr", None)


def _statement_call(statement: ast.stmt) -> str | None:
    """Name of the call a statement is made of (``f(...)``, ``x = f(...)``, ``return f(...)``)."""
    value = getattr(statement, "value", None)
    return _called_name(value) if isinstance(value, ast.Call) else None


def test_every_torchrun_worker_loads_its_backend_in_turn():
    package = Path(worker_entry.__file__).resolve().parents[1]
    launched = sorted(
        keyword.value.value
        for path in (package / "runtime").glob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and _called_name(node) == "run_torchrun_worker"
        for keyword in node.keywords
        if keyword.arg == "module"
    )
    assert launched == [
        f"slide2vec.distributed.{name}"
        for name in ("dense_image_worker", "dense_worker", "direct_embed_worker", "image_worker", "pipeline_worker")
    ]
    for module in launched:
        tree = ast.parse((package.parent / f"{module.replace('.', '/')}.py").read_text(encoding="utf-8"))
        called = [_called_name(node) for node in ast.walk(tree) if isinstance(node, ast.Call)]
        assert "load_backend_in_turn" in called, module
        assert "_load_backend" not in called, module
        # compute_embedded_slides loads the backend itself: it must find it loaded already.
        encodes = [
            (block, index)
            for node in ast.walk(tree)
            for block in (getattr(node, field, None) for field in ("body", "orelse", "finalbody"))
            if isinstance(block, list)
            for index, statement in enumerate(block)
            if _statement_call(statement) == "compute_embedded_slides"
        ]
        assert len(encodes) == called.count("compute_embedded_slides"), module
        for block, index in encodes:
            assert "load_backend_in_turn" in [_statement_call(earlier) for earlier in block[:index]], (
                f"{module}:{block[index].lineno} encodes before it loads in turn"
            )


class _CountingModel:
    def __init__(self) -> None:
        self.loads = 0

    def _load_backend(self):
        self.loads += 1
        return "backend"


def test_without_a_launch_dir_the_backend_loads_directly(monkeypatch):
    monkeypatch.delenv(worker_entry.MODEL_LOAD_DIR_ENV, raising=False)
    model = _CountingModel()

    assert load_backend_in_turn(model) == "backend"
    assert model.loads == 1
