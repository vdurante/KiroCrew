"""A Task Runner run's shared workflow run carries the name the Projects page shows.

A background start (``start_background``: the ``task_run`` tool, ``/task run``, the
Projects page's New task) registers its workflow run while the project is still the
placeholder, named after the spec file's stem. ``run()`` then names the project
(``auto_name``: the spec's ``# `` heading, else the title-cased stem), and a person
can rename a stopped project. These tests read the record the Workflows tab,
``workflow_list`` and ``workflow_status`` show, beside ``TaskRunner.status()``
(what ``GET /api/taskrunner`` returns to the Projects page).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from taskrunner_helpers import _make_mock_sessions

from kiro_crew.task_models import TaskStatus
from kiro_crew.taskrunner import Task, TaskRunner
from kiro_crew.workflows.service import WorkflowService
from kiro_crew.workflows.store import WorkflowRunStore

pytestmark = pytest.mark.asyncio


def _runner(tmp_path: Path, service: WorkflowService) -> TaskRunner:
    runner = TaskRunner(sessions=_make_mock_sessions(), auto_test=False, work_dir=tmp_path / "w")
    runner.attach_workflow_service(service)
    runner._decompose = AsyncMock(
        return_value=[Task(index=1, title="Build the page", description="build it")]
    )

    async def _passes(project, _history_key) -> None:
        for task in project.tasks:
            task.status = TaskStatus.PASSED

    runner._execute_tasks = AsyncMock(side_effect=_passes)
    return runner


def _projects_name(runner: TaskRunner, task_id: str) -> str:
    return next(r["name"] for r in runner.status()["runs"] if r["task_id"] == task_id)


def _listed_name(service: WorkflowService, run_id: str) -> str:
    return next(r["name"] for r in service.list_runs() if r["run_id"] == run_id)


@pytest.mark.parametrize(
    ("spec_text", "shown"),
    [
        ("# Add a login page\n\nA form with two fields.\n", "Add a login page"),
        ("A form with two fields.\n", "Task 3F9A1C2E"),
    ],
    ids=["heading", "no-heading"],
)
async def test_a_background_start_publishes_the_name_projects_shows(
    tmp_path: Path, spec_text: str, shown: str
) -> None:
    service = WorkflowService(sessions=_make_mock_sessions(), persist=False)
    runner = _runner(tmp_path, service)
    spec = tmp_path / "TASK_3f9a1c2e.md"
    spec.write_text(spec_text, encoding="utf-8")

    task_id = await runner.start_background(str(spec), source="mcp")
    await runner._tasks[task_id]

    run = runner._runs[task_id]
    assert run.status == "completed"
    assert _projects_name(runner, task_id) == shown
    assert _listed_name(service, run.workflow_run_id) == shown, (
        f"Projects shows {shown!r}; workflow_list shows "
        f"{_listed_name(service, run.workflow_run_id)!r}"
    )
    assert len(service.list_runs()) == 1


async def test_the_published_name_survives_a_gateway_restart(tmp_path: Path) -> None:
    store_dir = tmp_path / "wf"
    service = WorkflowService(sessions=_make_mock_sessions(), store=WorkflowRunStore(store_dir))
    runner = _runner(tmp_path, service)
    spec = tmp_path / "TASK_3f9a1c2e.md"
    spec.write_text("# Add a login page\n", encoding="utf-8")
    task_id = await runner.start_background(str(spec), source="mcp")
    await runner._tasks[task_id]
    run_id = runner._runs[task_id].workflow_run_id

    reloaded = WorkflowService(sessions=_make_mock_sessions(), store=WorkflowRunStore(store_dir))
    assert reloaded.status(run_id)["name"] == "Add a login page"


async def test_the_project_checkpoint_holds_the_name_before_the_record_does(
    tmp_path: Path,
) -> None:
    """A crash between the two writes must not leave Workflows ahead of Projects."""
    service = WorkflowService(sessions=_make_mock_sessions(), persist=False)
    runner = _runner(tmp_path, service)
    written: list[set[str]] = []
    checkpoint, publish = runner._apersist_runs, service.set_name

    async def _checkpoint() -> None:
        names = {r.name for r in runner._runs.values()}
        await checkpoint()
        written.append(names)

    async def _publish(run_id: str, name: str) -> bool:
        assert any(name in names for names in written), f"{name!r} published before saved"
        return await publish(run_id, name)

    runner._apersist_runs = _checkpoint  # type: ignore[method-assign]
    service.set_name = _publish  # type: ignore[method-assign]
    spec = tmp_path / "TASK_3f9a1c2e.md"
    spec.write_text("# Add a login page\n", encoding="utf-8")
    task_id = await runner.start_background(str(spec), source="mcp")
    await runner._tasks[task_id]

    assert runner._runs[task_id].status == "completed"
    assert _listed_name(service, runner._runs[task_id].workflow_run_id) == "Add a login page"


async def test_a_rename_before_a_retry_reaches_the_workflow_run(tmp_path: Path) -> None:
    service = WorkflowService(sessions=_make_mock_sessions(), persist=False)
    runner = _runner(tmp_path, service)
    run = await runner.plan("build the page")
    run.tasks[0].status = TaskStatus.FAILED
    run.status = "failed"
    # PATCH /api/taskrunner/{id}/name does exactly this (dashboard/handlers/taskrunner.py).
    run.name = "Login page, second try"
    await runner._apersist_runs()

    await runner.retry_from_task(run.task_id, 1)
    await runner._tasks[run.task_id]

    assert run.status == "completed"
    assert _listed_name(service, run.workflow_run_id) == "Login page, second try"
    assert len(service.list_runs()) == 1


@pytest.mark.parametrize("how", ["named-start", "plan"])
async def test_a_run_already_named_alike_keeps_its_name(tmp_path: Path, how: str) -> None:
    """Left alone: an explicit name, and a plan, register the name Projects shows."""
    service = WorkflowService(sessions=_make_mock_sessions(), persist=False)
    runner = _runner(tmp_path, service)
    if how == "named-start":
        spec = tmp_path / "TASK_3f9a1c2e.md"
        spec.write_text("# Add a login page\n", encoding="utf-8")
        task_id = await runner.start_background(str(spec), name="Login", source="mcp")
        await runner._tasks[task_id]
        expected = "Login"
    else:
        run = await runner.plan("build the page", workflow_name="Login")
        task_id = run.task_id
        await runner.execute_plan(task_id)
        await runner._tasks[task_id]
        expected = "Login"
    run = runner._runs[task_id]
    assert run.status == "completed"
    assert _projects_name(runner, task_id) == expected
    assert _listed_name(service, run.workflow_run_id) == expected
