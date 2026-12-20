"""An ended Task Runner run whose plan is edited reads paused in its workflow run too.

A step edit on a failed or cancelled run (``TaskRunner.update_plan``) moves the run back to
``planned`` and publishes the new plan with ``pause=True``; the still-terminal workflow run
refused that pause and kept reading ``failed``/``cancelled`` with the old error. These tests
drive the real ``TaskRunner`` and ``WorkflowService``; a stand-in ends the steps.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from taskrunner_helpers import _make_mock_sessions

import kiro_crew.taskrunner as taskrunner_module
from kiro_crew.task_models import TaskStatus
from kiro_crew.taskrunner import TaskRunner
from kiro_crew.workflows.service import WorkflowService
from kiro_crew.workflows.store import WorkflowRunStore

pytestmark = pytest.mark.asyncio

_PLAN = (
    "agents:\n"
    "  build:\n"
    "    prompt: build it\n"
    "  check:\n"
    "    prompt: check it\n"
    "    depends_on: [build]\n"
)


def _steps(run, *, edit: str = "") -> list[dict]:
    return [
        {
            "title": t.title + (edit if t.index == 1 else ""),
            "description": t.description,
            "depends_on": t.depends_on,
        }
        for t in run.tasks
    ]


async def _planned(tmp_path: Path) -> tuple[TaskRunner, WorkflowService, object]:
    sessions = _make_mock_sessions()
    svc = WorkflowService(sessions=sessions, store=WorkflowRunStore(tmp_path / "wf"))
    runner = TaskRunner(
        sessions=sessions, auto_test=False, work_dir=tmp_path / "work", workflow_service=svc
    )
    run = await runner.plan(_PLAN, source="yaml")
    assert run.status == "planned"
    assert svc.status(run.workflow_run_id)["status"] == "paused"
    return runner, svc, run


async def _failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runner, svc, run = await _planned(tmp_path)

    async def _step_fails(*, run, task, **_kw) -> bool:
        task.status = TaskStatus.FAILED
        task.error = "tests failed"
        return False

    async def _no_replan(*_a, **_kw) -> bool:
        return False

    async def _no_lesson(*_a, **_kw) -> None:
        return None

    monkeypatch.setattr(taskrunner_module, "execute_single_task", _step_fails)
    monkeypatch.setattr(runner, "_try_replan", _no_replan)
    monkeypatch.setattr(runner, "_extract_lesson", _no_lesson)
    await runner.execute_plan(run.task_id)
    await runner._tasks[run.task_id]
    assert run.status == "failed"
    assert svc.status(run.workflow_run_id)["status"] == "failed"
    return runner, svc, run


async def _cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runner, svc, run = await _planned(tmp_path)
    assert await runner.cancel_paused(run.task_id) is True
    assert run.status == "cancelled"
    assert svc.status(run.workflow_run_id)["status"] == "cancelled"
    return runner, svc, run


@pytest.mark.parametrize("ended", [_failed, _cancelled], ids=["failed", "cancelled"])
async def test_an_edited_ended_run_reads_paused_like_a_fresh_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended
) -> None:
    runner, svc, run = await ended(tmp_path, monkeypatch)
    await runner.update_plan(run.task_id, _steps(run, edit=" (edited)"))
    assert run.status == "planned"
    snap = svc.status(run.workflow_run_id)
    assert (snap["status"], snap["error"]) == ("paused", None), (
        f"the Task Runner run reads {run.status!r} after the plan edit, but its workflow "
        f"run {run.workflow_run_id} reads {snap['status']!r} (error {snap['error']!r})"
    )
    assert [r["run_id"] for r in svc.list_runs()] == [run.workflow_run_id]
    assert "(edited)" in (svc.result(run.workflow_run_id) or {}).get("source", "")


@pytest.mark.parametrize("ended", [_failed, _cancelled], ids=["failed", "cancelled"])
async def test_the_edited_run_still_starts_and_ends_on_the_same_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended
) -> None:
    runner, svc, run = await ended(tmp_path, monkeypatch)
    await runner.update_plan(run.task_id, _steps(run, edit=" (edited)"))

    async def _step_passes(*, run, task, **_kw) -> bool:
        task.status = TaskStatus.PASSED
        task.result = "ok"
        return True

    monkeypatch.setattr(taskrunner_module, "execute_single_task", _step_passes)
    await runner.execute_plan(run.task_id)
    await runner._tasks[run.task_id]
    assert run.status == "completed"
    snap = svc.status(run.workflow_run_id)
    assert snap["status"] == "finished"
    assert [r["run_id"] for r in svc.list_runs()] == [run.workflow_run_id]
    events = [e["type"] for e in svc.result(run.workflow_run_id)["events"]]
    assert [t for t in events if t.startswith("run_") and t != "run_started"] == ["run_finished"]
    assert events[-1] == "run_finished"


async def test_a_fresh_plan_edit_keeps_its_paused_record(tmp_path: Path) -> None:
    runner, svc, run = await _planned(tmp_path)
    await runner.update_plan(run.task_id, _steps(run, edit=" (edited)"))
    snap = svc.status(run.workflow_run_id)
    assert (snap["status"], snap["error"]) == ("paused", None)
    events = [e["type"] for e in svc.result(run.workflow_run_id)["events"]]
    assert events == ["run_started", "phase_started"]


async def test_a_paused_run_step_edit_keeps_its_paused_record(tmp_path: Path) -> None:
    """``update_task`` on a paused run publishes with ``pause=False`` and keeps its record."""
    runner, svc, run = await _planned(tmp_path)
    run.status = "paused"
    await runner.update_task(run.task_id, 2, {"title": "check it twice"})
    assert svc.status(run.workflow_run_id)["status"] == "paused"


async def test_an_edited_run_whose_record_is_gone_gets_no_new_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record evicted from the history is not recreated by an edit."""
    runner, svc, run = await _cancelled(tmp_path, monkeypatch)
    assert await svc.registry.delete_async(run.workflow_run_id) is True
    await runner.update_plan(run.task_id, _steps(run, edit=" (edited)"))
    assert run.status == "planned"
    assert svc.list_runs() == []


@pytest.mark.parametrize("ended", [_failed, _cancelled], ids=["failed", "cancelled"])
async def test_a_stop_after_the_edit_stops_the_run_and_not_the_edit_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended
) -> None:
    """No await of the edit sees the record running with a task a Stop could cancel."""
    runner, svc, run = await ended(tmp_path, monkeypatch)
    svc.attach_task_runner(runner)  # as the gateway does, so Cancel reaches the Task Runner
    seen: list[tuple[str, bool]] = []
    persist = svc.registry.persist_async

    async def _spy(run_id: str) -> None:
        handle = svc.registry.get(run_id)
        seen.append((handle.status, handle.task is asyncio.current_task()))
        await persist(run_id)

    monkeypatch.setattr(svc.registry, "persist_async", _spy)
    await runner.update_plan(run.task_id, _steps(run, edit=" (edited)"))
    monkeypatch.setattr(svc.registry, "persist_async", persist)
    assert seen and not any(bound for _status, bound in seen), seen
    assert "running" not in [status for status, _bound in seen], seen
    assert svc.registry.get(run.workflow_run_id).task is None
    assert await svc.cancel(run.workflow_run_id) is True
    assert run.status == "cancelled"
    assert svc.status(run.workflow_run_id)["status"] == "cancelled"


@pytest.mark.parametrize("ended", [_failed, _cancelled], ids=["failed", "cancelled"])
async def test_the_edit_is_saved_before_its_record_reopens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended
) -> None:
    """Persist before publish: a crash after the reopen never finds the edit unsaved."""
    runner, svc, run = await ended(tmp_path, monkeypatch)
    saved: list[bool] = []
    persist = svc.registry.persist_async

    async def _spy(run_id: str) -> None:
        if svc.registry.get(run_id).status == "paused":
            saved.append("(edited)" in runner._runs_path().read_text(encoding="utf-8"))
        await persist(run_id)

    monkeypatch.setattr(svc.registry, "persist_async", _spy)
    await runner.update_plan(run.task_id, _steps(run, edit=" (edited)"))
    assert saved and all(saved), saved


async def test_a_run_started_while_the_edit_saves_keeps_its_running_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, svc, run = await _failed(tmp_path, monkeypatch)
    save, raced = runner._apersist_runs, []

    async def _save_while_a_run_binds() -> None:
        if not raced:  # a Run's _workflow_rebind lands while the edit is being saved
            raced.append(await svc.rebind(run.workflow_run_id, asyncio.current_task()))
        await save()

    monkeypatch.setattr(runner, "_apersist_runs", _save_while_a_run_binds)
    await runner.update_plan(run.task_id, _steps(run, edit=" (edited)"))
    assert raced == [True]
    assert svc.status(run.workflow_run_id)["status"] == "running"
