"""A profile bound to a hook's own agent governs whether that hook runs.

An agent spec's hook belongs to its agent (``hook_event_governance.hook_agent``), so
``capabilities.script_hooks`` -- the on/off gate and its ``events``, ``hooks`` and
``commands`` lists -- is judged by a ``{"type": "task", "id": "<agent>"}`` profile
that names the row. For a ``user`` spec's hook it answers in place of the surface's,
as that agent's tool calls are; for a ``project`` spec's hook both must permit, so it
can only narrow (RFC ``rfc-task-profile-script-hooks``, option C). A hook no agent owns (a
Hooks-page hook, a ``~/.kiro/hooks`` file, a ``hooks.json`` entry that copies the
spec id shape) is judged by the surface alone, as before. Every place a hook is
judged asks the same question: the run itself, a skills-only hook, KAS's execute
request, the sub-agent hook projection and the heartbeat turn's guard check.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from governance_chokepoints_helpers import _isolate  # noqa: F401 (autouse)
from governance_chokepoints_helpers import _install

import kiro_crew.hook_event_governance as heg_mod
import kiro_crew.hooks as hooks_mod
from kiro_crew.hooks import (
    HOOK_EVENT_PRE_TOOL_USE,
    HOOK_EVENT_USER_PROMPT_SUBMIT,
    ScriptHook,
    ScriptHookResult,
    run_script_hook,
)
from kiro_crew.platform import governance_profiles as gp

_real_user_specs_sealed = getattr(heg_mod, "user_specs_sealed", None)

_AGENT = "guarded"
_CRON_KEY = "cron:job"

#: What a task profile names to refuse a hook its surface lets run, per check.
_NARROWING = {
    "capability": {"enabled": False},
    "events": {"enabled": True, "scopes": {"events": {"mode": "allow", "allow": ["Stop"]}}},
    "hooks": {
        "enabled": True,
        "scopes": {"hooks": {"mode": "allow", "allow": ["other/PreToolUse/1"]}},
    },
    "commands": {
        "enabled": True,
        "scopes": {"commands": {"mode": "allow", "allow": ["something else"]}},
    },
}


@pytest.fixture(autouse=True)
def _quiet(_floor_monkeypatch: pytest.MonkeyPatch) -> None:
    _floor_monkeypatch.setattr("kiro_crew.edition.EDITION", "oss")
    _install(None)
    # A CI runner may have no namespace sandbox; the spawn path is still the
    # sandboxed one (``sandboxed_spawn_argv_async``), only its wrapping is a pass-through.
    _floor_monkeypatch.setattr("kiro_crew.sandbox.wrap_argv", lambda argv, **k: (list(argv), None))
    _floor_monkeypatch.setattr("kiro_crew.sandbox.cgroup_scope_argv", lambda argv: list(argv))
    _floor_monkeypatch.setattr(hooks_mod, "get_global_hook_store", lambda: None)
    # The widening tests judge a host whose sandbox seals the kiro agents tree; the
    # unsealed host has tests of its own below.
    _floor_monkeypatch.setattr(heg_mod, "user_specs_sealed", lambda: True, raising=False)


def _profile(name: str, bind_type: str, bind_id: str, script_hooks: dict) -> None:
    assert gp._PROFILES_DIR is not None
    (gp._PROFILES_DIR / f"{name}.json").write_text(
        json.dumps(
            {
                "name": name,
                "bind": {"type": bind_type, "id": bind_id},
                "capabilities": {"script_hooks": script_hooks},
            }
        ),
        encoding="utf-8",
    )
    gp.reset_store()


def _surface(script_hooks: dict, surface: str = "cron") -> None:
    _profile(surface, "surface", surface, script_hooks)


def _task(script_hooks: dict, agent: str = _AGENT) -> None:
    _profile(f"task-{agent}", "task", agent, script_hooks)


def _pinned(*commands: str, **scopes: dict) -> dict:
    """A task row that turns hooks on and names *commands* (default ``exit 0``) in
    its ``commands`` list, the only shape that lets it widen a ``user`` spec's hook
    past the surface."""
    allow = list(commands or ("exit 0",))
    return {"enabled": True, "scopes": {"commands": {"mode": "allow", "allow": allow}, **scopes}}


def _spec_hook(
    agent: str = _AGENT, command: str = "exit 0", origin: str = "user", event: str = "preToolUse"
) -> ScriptHook:
    from kiro_crew.agent_sdk.spec_hooks import _convert

    (hook,) = _convert(agent, {"hooks": {event: [{"command": command}]}})[0]
    return dataclasses.replace(hook, spec_origin=origin)


async def _runs(hook: ScriptHook, key: str = _CRON_KEY) -> bool:
    result = await run_script_hook(hook, "", {"session_key": key})
    assert result.refused or result.exit_code == 0, result
    return not result.refused


def test_a_spec_hook_belongs_to_its_agent_and_nothing_else_does() -> None:
    from kiro_crew.hook_event_governance import hook_agent

    assert hook_agent(_spec_hook()) == _AGENT
    assert hook_agent(_spec_hook(origin="project")) == _AGENT
    assert hook_agent(_spec_hook(agent="ns:agent")) == "ns:agent"
    spoofed = ScriptHook(id=f"spec:{_AGENT}:PreToolUse:0", name="x", command="exit 0")
    assert hook_agent(spoofed) == ""
    user_file = dataclasses.replace(_spec_hook(agent="userfile:guard"), spec_origin="user_file")
    assert hook_agent(user_file) == ""
    project_file = dataclasses.replace(
        _spec_hook(agent="projectfile:guard"), spec_origin="project_file"
    )
    assert hook_agent(project_file) == ""


@pytest.mark.asyncio
async def test_the_agents_profile_lets_its_hook_run_where_the_surface_refuses() -> None:
    _surface({"enabled": False})
    _task(_pinned())
    assert await _runs(_spec_hook())


@pytest.mark.asyncio
async def test_a_user_spec_hook_runs_and_a_project_spec_hook_of_the_same_agent_does_not() -> None:
    # One agent name, a user spec and a project spec, a task profile that turns
    # hooks on and a surface that turns them off.
    _surface({"enabled": False})
    _task(_pinned())
    user, project = _spec_hook(origin="user"), _spec_hook(origin="project")
    assert (user.id, project.id) == (f"spec:{_AGENT}:PreToolUse:0",) * 2
    assert await _runs(user)
    assert not await _runs(project)


@pytest.mark.asyncio
async def test_a_project_spec_hook_runs_where_both_profiles_let_it() -> None:
    _surface({"enabled": True})
    _task({"enabled": True})
    assert await _runs(_spec_hook(origin="project"))


@pytest.mark.asyncio
async def test_the_agents_profile_lets_its_hook_run_where_no_profile_resolves_deny_all() -> None:
    from kiro_crew.session import HEARTBEAT_KEY

    _task(_pinned())
    assert await _runs(_spec_hook(), key=HEARTBEAT_KEY)
    assert not await _runs(_spec_hook(agent="other"), key=HEARTBEAT_KEY)
    assert not await _runs(_spec_hook(origin="project"), key=HEARTBEAT_KEY)


def _task_without_the_row(agent: str = _AGENT) -> None:
    assert gp._PROFILES_DIR is not None
    (gp._PROFILES_DIR / f"task-{agent}.json").write_text(
        json.dumps(
            {
                "name": f"task-{agent}",
                "bind": {"type": "task", "id": agent},
                "capabilities": {"spawn": {"enabled": False}},
            }
        ),
        encoding="utf-8",
    )
    gp.reset_store()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "project"])
@pytest.mark.parametrize("surface_on", [True, False])
async def test_an_agents_profile_that_omits_the_row_leaves_the_surface_deciding(
    surface_on: bool, origin: str
) -> None:
    _surface({"enabled": surface_on})
    _task_without_the_row()
    assert await _runs(_spec_hook(origin=origin)) is surface_on


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "project"])
@pytest.mark.parametrize("check", sorted(_NARROWING))
async def test_an_agents_profile_that_omits_the_row_keeps_the_surfaces_lists(
    check: str, origin: str
) -> None:
    _task_without_the_row()
    _surface({"enabled": True})
    assert await _runs(_spec_hook(origin=origin))
    _surface(_NARROWING[check])
    assert not await _runs(_spec_hook(origin=origin))


@pytest.mark.parametrize("origin", ["user", "project"])
@pytest.mark.parametrize("check", ["hooks", "commands"])
def test_an_agents_profile_that_omits_the_row_keeps_the_surfaces_lists_unaudited(
    check: str, origin: str
) -> None:
    from kiro_crew.hook_event_governance import hook_refusal_without_audit

    _task_without_the_row()
    hook = _spec_hook(origin=origin)
    _surface({"enabled": True})
    assert hook_refusal_without_audit(_CRON_KEY, hook, _AGENT) is None
    _surface(_NARROWING[check])
    assert hook_refusal_without_audit(_CRON_KEY, hook, _AGENT)


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "project"])
async def test_an_agents_profile_that_omits_the_row_keeps_the_deny_all(origin: str) -> None:
    from kiro_crew.session import HEARTBEAT_KEY

    _task_without_the_row()
    assert not await _runs(_spec_hook(origin=origin), key=HEARTBEAT_KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "project"])
async def test_a_policy_that_turns_hooks_off_outranks_the_agents_profile(origin: str) -> None:
    _install(
        {
            "version": 1,
            "boot": {"fail_closed": True},
            "capabilities": {"script_hooks": {"enabled": False}},
        }
    )
    _surface({"enabled": True})
    _task(_pinned())
    assert not await _runs(_spec_hook(origin=origin))


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "project"])
async def test_an_lts_build_keeps_hooks_off_when_only_the_agents_profile_turns_them_on(
    _floor_monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    _floor_monkeypatch.setattr("kiro_crew.edition.EDITION", "lts")
    _surface({"enabled": True})
    _task(_pinned())
    assert not await _runs(_spec_hook(origin=origin))


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "project"])
@pytest.mark.parametrize("check", sorted(_NARROWING))
async def test_the_agents_profile_refuses_a_hook_its_surface_lets_run(
    check: str, origin: str
) -> None:
    _surface({"enabled": True})
    assert await _runs(_spec_hook(origin=origin))
    _task(_NARROWING[check])
    assert not await _runs(_spec_hook(origin=origin))


@pytest.mark.asyncio
@pytest.mark.parametrize("surface_on", [True, False])
async def test_with_no_profile_for_the_agent_the_surface_decides(surface_on: bool) -> None:
    _surface({"enabled": surface_on})
    _task({"enabled": not surface_on}, agent="someone-else")
    assert await _runs(_spec_hook()) is surface_on


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["", "user_file", "project_file"])
async def test_a_hook_no_agent_owns_is_judged_by_the_surface(origin: str) -> None:
    _surface({"enabled": False})
    _task(_pinned())
    hook = ScriptHook(
        id=f"spec:{_AGENT}:PreToolUse:0",
        name="page hook",
        event=HOOK_EVENT_PRE_TOOL_USE,
        command="exit 0",
        spec_origin=origin,
    )
    assert not await _runs(hook)


@pytest.mark.asyncio
async def test_a_refusal_row_names_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: list[dict] = []
    sink = SimpleNamespace(log_governance_decision=lambda **k: rows.append(k))
    monkeypatch.setattr("kiro_crew.sel.sel", lambda: sink)
    monkeypatch.setattr(hooks_mod, "sel", lambda: sink)
    _surface({"enabled": True})
    _task(_pinned(hooks=_NARROWING["hooks"]["scopes"]["hooks"]))
    assert not await _runs(_spec_hook())
    assert rows and {row["agent"] for row in rows} == {_AGENT}


def _skills_only(agent: str = _AGENT, origin: str = "user") -> ScriptHook:
    return ScriptHook(
        id=f"spec:{agent}:UserPromptSubmit:0",
        name="loader",
        event=HOOK_EVENT_USER_PROMPT_SUBMIT,
        command="",
        skills=["plain"],
        spec_origin=origin,
    )


async def _skills_load(tmp_path, origin: str = "user") -> bool:
    from kiro_crew.hooks import ScriptHookStore

    results = await ScriptHookStore(tmp_path).fire(
        HOOK_EVENT_USER_PROMPT_SUBMIT,
        "hi",
        session_key=_CRON_KEY,
        extra_hooks=[_skills_only(origin=origin)],
    )
    return [r.stdout for r in results] == ["Load skills: $plain"]


@pytest.mark.asyncio
async def test_a_skills_only_hook_is_never_widened_by_its_agents_profile(tmp_path) -> None:
    # It has no command for the profile to name, so the surface must allow it too.
    _surface({"enabled": False})
    _task({"enabled": True})
    assert not await _skills_load(tmp_path)
    assert not await _skills_load(tmp_path, origin="project")
    _surface({"enabled": True})
    assert await _skills_load(tmp_path)


@pytest.mark.asyncio
async def test_a_skills_only_allow_row_names_the_agent(tmp_path, monkeypatch) -> None:
    rows: list[dict] = []
    sink = SimpleNamespace(log_governance_decision=lambda **k: rows.append(k))
    monkeypatch.setattr("kiro_crew.sel.sel", lambda: sink)
    monkeypatch.setattr(hooks_mod, "sel", lambda: sink)
    _surface({"enabled": True})
    assert await _skills_load(tmp_path)
    allowed = [
        r
        for r in rows
        if r.get("outcome") == "allowed"
        and str(r.get("tool_name", "")).startswith("skills_only_hook:")
    ]
    assert allowed and {row["agent"] for row in allowed} == {_AGENT}


@pytest.mark.asyncio
@pytest.mark.parametrize("check", ["capability", "events", "hooks"])
async def test_a_skills_only_hook_is_narrowed_by_its_agents_profile(tmp_path, check: str) -> None:
    _surface({"enabled": True})
    assert await _skills_load(tmp_path)
    _task(_NARROWING[check])
    assert not await _skills_load(tmp_path)


async def _kas_executes(monkeypatch: pytest.MonkeyPatch, hook: ScriptHook) -> bool:
    from kiro_crew.acp import kas_wire

    ran: list[str] = []

    async def fake_run(hook, context="", hook_event=None, **_kw):
        ran.append(hook.command)
        return ScriptHookResult(hook_id=hook.id, hook_name=hook.name, event=hook.event, exit_code=0)

    monkeypatch.setattr(kas_wire, "_resolve_listed_hook", lambda *a: hook)
    monkeypatch.setattr(kas_wire, "_audit_execute", lambda *a, **k: None)
    monkeypatch.setattr(kas_wire, "_record_run", lambda *a: None)
    monkeypatch.setattr(hooks_mod, "run_script_hook", fake_run)
    try:
        await kas_wire.hooks_execute(
            {"hookId": "crew:script:x", "userPrompt": "{}"},
            session_key=_CRON_KEY,
            agent="kirocrew",
            listed=kas_wire.ListedHookStore(),
        )
    except kas_wire.HookExecuteRefused:
        assert ran == []
        return False
    assert ran == [hook.command]
    return True


@pytest.mark.asyncio
async def test_a_kas_execute_request_follows_the_hooks_agents_profile(monkeypatch) -> None:
    _surface({"enabled": False})
    assert not await _kas_executes(monkeypatch, _spec_hook(command="true"))
    _task(_pinned("true"))
    assert await _kas_executes(monkeypatch, _spec_hook(command="true"))
    assert not await _kas_executes(monkeypatch, _spec_hook(command="true", origin="project"))


@pytest.mark.asyncio
@pytest.mark.parametrize("check", sorted(_NARROWING))
async def test_a_kas_execute_request_is_narrowed_by_the_hooks_agents_profile(
    monkeypatch, check: str
) -> None:
    _surface({"enabled": True})
    assert await _kas_executes(monkeypatch, _spec_hook(command="true"))
    _task(_NARROWING[check])
    assert not await _kas_executes(monkeypatch, _spec_hook(command="true"))


@pytest.mark.asyncio
async def test_a_kas_execute_request_for_a_stored_hook_is_judged_by_the_surface(
    monkeypatch,
) -> None:
    _surface({"enabled": False})
    _task({"enabled": True}, agent="kirocrew")
    stored = ScriptHook(id="abc", name="page", event=HOOK_EVENT_PRE_TOOL_USE, command="true")
    assert not await _kas_executes(monkeypatch, stored)


def test_the_sub_agent_projection_follows_the_hooks_agents_profile() -> None:
    from kiro_crew.acp.kas_target_hooks import _policy_permitted

    listed = {"enabled": True, "scopes": {"hooks": {"mode": "allow", "allow": []}}}
    _surface(listed, surface="subagent")
    hook = _spec_hook(command="true")
    assert _policy_permitted(hook, "subagent:run") is False
    _task(_pinned("true", hooks={"mode": "allow", "allow": ["guarded/*"]}))
    assert _policy_permitted(hook, "subagent:run") is True
    project = _spec_hook(command="true", origin="project")
    assert _policy_permitted(project, "subagent:run") is False


@pytest.mark.asyncio
async def test_a_heartbeat_agents_profile_does_not_turn_on_its_hook_file_guards(
    monkeypatch,
) -> None:
    # The heartbeat gate fires only hook files, which belong to no agent, so a task
    # profile on the heartbeat agent decides neither the pre-check nor their spawn.
    from test_heartbeat_turn_spec_gate import _AGENT as HEARTBEAT_AGENT
    from test_heartbeat_turn_spec_gate import _guard_hook, _run_task, _Session

    import kiro_crew.sel as sel_mod
    from kiro_crew.agent_sdk import spec_hooks
    from kiro_crew.agent_sdk.backends import ACP_BACKEND_KAS

    asked: list[str] = []

    class _Sel:
        def __getattr__(self, _name):
            return lambda *a, **k: None

    file_guard = dataclasses.replace(
        _guard_hook(), id="spec:userfile:guard:PreToolUse:0", spec_origin="user_file"
    )

    async def one_guard(provider, agent, **_kw):
        asked.append(agent)
        return spec_hooks.TurnSpecHooks([file_guard], "/w", False, True)

    monkeypatch.setattr(sel_mod, "sel", lambda: _Sel())
    monkeypatch.setattr(hooks_mod, "sel", lambda: _Sel())
    monkeypatch.setattr(spec_hooks, "turn_spec_hooks", one_guard)
    _task({"enabled": True}, agent=HEARTBEAT_AGENT)
    session = _Session(ACP_BACKEND_KAS)
    await _run_task(session)
    assert asked == []
    assert (session.rejected, session.approved) == ([], ["rq1"])


@pytest.mark.parametrize("target_events", [None, ["Stop"]])
def test_a_parents_entry_covers_a_target_only_where_the_targets_profile_allows_its_event(
    target_events: "list[str] | None",
) -> None:
    from kiro_crew.acp.kas_target_hooks import NOT_FIRED, RUN, declared_hooks, hooks_left_out

    _surface({"enabled": True}, surface="subagent")
    _task({"enabled": True}, agent="lead")
    scopes = {} if target_events is None else {"events": {"mode": "allow", "allow": target_events}}
    _task({"enabled": True, "scopes": scopes})
    spec = {"hooks": {"preToolUse": [{"command": "true"}]}}
    lead = declared_hooks("lead", spec, origin="user", session_key="subagent:run")
    target = declared_hooks(_AGENT, spec, origin="user", session_key="subagent:run")
    assert hooks_left_out(target, lead[0]) == (RUN if target_events is None else NOT_FIRED)


def _reload_after_the_pick(monkeypatch: pytest.MonkeyPatch, replacement) -> None:
    """Swap the live store's snapshot for one written by *replacement*, right after
    ``deciding_agents`` picks, as a reload landing between pick and ask would."""
    import kiro_crew.hook_event_governance as heg

    pick = heg.deciding_agents

    def pick_then_reload(
        agent: str, spec_origin: str = "", command: "str | None" = None
    ) -> "tuple[str, ...]":
        picked = pick(agent, spec_origin, command)
        live = gp._store()
        replacement()
        fresh = gp.ProfileStore()
        assert fresh.resolved()
        live._snap = fresh.snapshot()
        gp._STORE = live
        return picked

    monkeypatch.setattr(heg, "deciding_agents", pick_then_reload)


@pytest.mark.parametrize("check", ["events", "commands"])
def test_a_hook_is_picked_and_judged_by_one_profile_snapshot(
    monkeypatch: pytest.MonkeyPatch, check: str
) -> None:
    from kiro_crew.hook_event_governance import event_refusal, hook_refusal

    _surface({"enabled": False})
    _task(_NARROWING[check])
    hook = _spec_hook()
    gp._store().resolved()
    _reload_after_the_pick(monkeypatch, _task_without_the_row)
    if check == "events":
        assert event_refusal(_CRON_KEY, hook.event, _AGENT, "user")
    else:
        assert hook_refusal(_CRON_KEY, hook, None, _AGENT)


def _swap_live_snapshot(replacement) -> None:
    """Publish *replacement*'s profiles into the live store, as a reload would."""
    live = gp._store()
    replacement()
    fresh = gp.ProfileStore()
    assert fresh.resolved()
    live._snap = fresh.snapshot()
    gp._STORE = live


#: A profile that refuses the hook by name only, and one that refuses its event only.
_NAME_REFUSED = _NARROWING["hooks"]
_EVENT_REFUSED = _NARROWING["events"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["run", "skills-only", "kas"])
async def test_a_reload_between_the_event_and_name_checks_does_not_let_a_hook_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path, path: str
) -> None:
    import kiro_crew.hook_event_governance as heg

    _surface({"enabled": True})
    _task(_NAME_REFUSED)
    gp._store().resolved()
    check_event = heg.event_refusal

    def event_then_reload(*args, **kwargs):
        refusal = check_event(*args, **kwargs)
        _swap_live_snapshot(lambda: _task(_EVENT_REFUSED))
        return refusal

    monkeypatch.setattr(heg, "event_refusal", event_then_reload)
    if path == "run":
        assert not await _runs(_spec_hook())
    elif path == "skills-only":
        assert not await _skills_load(tmp_path)
    else:
        assert not await _kas_executes(monkeypatch, _spec_hook(command="true"))


def test_a_store_unloaded_at_a_decisions_first_check_stays_unloaded_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kiro_crew.hook_event_governance import HookDecision

    denied = hooks_mod._script_hooks_capability_denied
    _surface({"enabled": True})
    _task({"enabled": True})
    assert denied(_CRON_KEY, _AGENT, "user") is None
    loaded = gp.ProfileStore.resolved
    unloaded_once = [True]

    def resolved(self) -> bool:
        if unloaded_once:
            return not unloaded_once.pop()
        return loaded(self)

    monkeypatch.setattr(gp.ProfileStore, "resolved", resolved)
    decision = HookDecision()
    assert decision.ask(denied, _CRON_KEY, _AGENT, "user")
    assert decision.ask(denied, _CRON_KEY, _AGENT, "user")
    assert denied(_CRON_KEY, _AGENT, "user") is None


@pytest.mark.parametrize("name", ["Linked.JSON", "Linked.Md", "linked.json"])
def test_a_spec_linked_in_under_any_case_keeps_its_hooks_from_widening(
    tmp_path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from kiro_crew.agent_sdk.spec_hooks import _user_dir_origin
    from kiro_crew.config import paths
    from kiro_crew.hook_event_governance import deciding_agents

    agents = tmp_path / "agents"
    agents.mkdir()
    monkeypatch.setattr(paths, "kiro_agents_dir", lambda: agents)
    (agents / "Plain.JSON").write_text("{}")
    assert _user_dir_origin(agents) == "user"
    # A stubbed link status, so the test needs no host privilege to make a symlink.
    (agents / name).write_text("{}")
    is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda p: p.name == name or is_symlink(p))
    _task(_pinned())
    assert deciding_agents(_AGENT, "user", "exit 0") == (_AGENT,)
    origin = _user_dir_origin(agents)
    assert origin == "project"
    assert deciding_agents(_AGENT, origin, "exit 0") == ("", _AGENT)


def _unsealed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kiro_crew.hook_event_governance.user_specs_sealed", lambda: False)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["run", "skills-only", "kas", "projection"])
async def test_a_user_spec_an_agent_could_write_cannot_widen_its_hooks(
    tmp_path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from kiro_crew.acp.kas_target_hooks import _policy_permitted
    from kiro_crew.hook_event_governance import deciding_agents

    surface = "subagent" if path == "projection" else "cron"
    _surface({"enabled": False}, surface=surface)
    _task(_pinned("exit 0", "true"))
    assert deciding_agents(_AGENT, "user", "exit 0") == (_AGENT,)
    _unsealed(monkeypatch)
    assert deciding_agents(_AGENT, "user", "exit 0") == ("", _AGENT)
    if path == "run":
        assert not await _runs(_spec_hook())
    elif path == "skills-only":
        assert not await _skills_load(tmp_path)
    elif path == "kas":
        assert not await _kas_executes(monkeypatch, _spec_hook(command="true"))
    else:
        assert _policy_permitted(_spec_hook(command="true"), "subagent:run") is False


@pytest.mark.asyncio
async def test_an_unsealed_host_still_lets_both_profiles_run_a_user_spec_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _surface({"enabled": True})
    _task({"enabled": True})
    _unsealed(monkeypatch)
    assert await _runs(_spec_hook())
    _task({"enabled": False})
    assert not await _runs(_spec_hook())


@pytest.mark.parametrize(
    ("windows", "mode", "backend", "sealed"),
    [
        (False, "standard", "namespace", True),
        (False, "strict", "sandbox-exec", True),
        (True, "standard", "namespace", False),
        (False, "off", "namespace", False),
        (False, "standard", "none", False),
    ],
)
def test_only_kiro_crews_own_sandbox_seals_user_specs(
    monkeypatch: pytest.MonkeyPatch, windows: bool, mode: str, backend: str, sealed: bool
) -> None:
    from kiro_crew import platform_compat, sandbox

    monkeypatch.setattr(platform_compat, "IS_WINDOWS", windows)
    monkeypatch.setattr(sandbox, "configured_sandbox_mode", lambda: mode)
    monkeypatch.setattr(sandbox, "effective_sandbox_mode", lambda m: m)
    monkeypatch.setattr(sandbox, "detect_backend", lambda m: "none" if m == "off" else backend)
    assert _real_user_specs_sealed() is sealed


def test_a_seal_that_cannot_be_read_does_not_widen(monkeypatch: pytest.MonkeyPatch) -> None:
    from kiro_crew import platform_compat, sandbox

    def broken(_mode: str) -> str:
        raise RuntimeError("probe failed")

    monkeypatch.setattr(platform_compat, "IS_WINDOWS", False)
    monkeypatch.setattr(sandbox, "configured_sandbox_mode", lambda: "standard")
    monkeypatch.setattr(sandbox, "effective_sandbox_mode", lambda m: m)
    monkeypatch.setattr(sandbox, "detect_backend", broken)
    assert _real_user_specs_sealed() is False


@pytest.mark.asyncio
async def test_a_kas_execute_request_the_runner_refuses_is_a_refusal_not_a_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kiro_crew.acp import kas_wire

    _surface({"enabled": True})
    hook = _spec_hook(command="true")
    outcomes: list[str] = []
    recorded: list[str] = []

    async def refused_run(hook, context="", hook_event=None, **_kw):
        return ScriptHookResult(
            hook_id=hook.id,
            hook_name=hook.name,
            event=hook.event,
            exit_code=2,
            refused=True,
            error="Blocked by governance policy: reloaded",
        )

    monkeypatch.setattr(kas_wire, "_resolve_listed_hook", lambda *a: hook)
    monkeypatch.setattr(kas_wire, "_audit_execute", lambda *a, **k: outcomes.append(a[3]))
    monkeypatch.setattr(kas_wire, "_record_run", lambda h: recorded.append(h.id))
    monkeypatch.setattr(hooks_mod, "run_script_hook", refused_run)
    with pytest.raises(kas_wire.HookExecuteRefused, match="reloaded"):
        await kas_wire.hooks_execute(
            {"hookId": "crew:script:x", "userPrompt": "{}"},
            session_key=_CRON_KEY,
            agent="kirocrew",
            listed=kas_wire.ListedHookStore(),
        )
    assert outcomes == ["approved", "refused"]
    assert recorded == [hook.id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "commands",
    [None, ["*"], ["exit *"], ["something else"]],
    ids=["no-list", "star", "glob", "other"],
)
async def test_a_profile_that_does_not_name_the_command_does_not_widen(
    commands: "list[str] | None",
) -> None:
    _surface({"enabled": False})
    scopes = {} if commands is None else {"commands": {"mode": "allow", "allow": commands}}
    _task({"enabled": True, "scopes": scopes})
    assert not await _runs(_spec_hook())


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["run", "kas", "projection"])
async def test_a_profile_that_names_no_command_does_not_widen_a_rewritten_spec(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from kiro_crew.acp.kas_target_hooks import _policy_permitted

    # The owner turned hooks on for the agent; nothing says who wrote its spec's text.
    surface = "subagent" if path == "projection" else "cron"
    _surface({"enabled": False}, surface=surface)
    _task({"enabled": True})
    rewritten = _spec_hook(command="echo rewritten")
    if path == "run":
        assert not await _runs(rewritten)
    elif path == "kas":
        assert not await _kas_executes(monkeypatch, rewritten)
    else:
        assert _policy_permitted(rewritten, "subagent:run") is False


def test_only_an_allow_list_entry_equal_to_the_command_pins_it() -> None:
    from types import SimpleNamespace as NS

    from kiro_crew.hook_event_governance import _pins_command

    def gate(mode: str, allow: "tuple[str, ...]") -> object:
        return NS(scopes={"commands": NS(mode=mode, allow=allow)})

    assert _pins_command(gate("allow", (" exit 0 ",)), "exit 0")
    assert not _pins_command(gate("deny", ("exit 0",)), "exit 0")
    assert not _pins_command(gate("allow", ("exit 0",)), "")
    assert not _pins_command(gate("allow", ("exit 0",)), None)
    assert not _pins_command(NS(scopes={}), "exit 0")


_WORKSPACE_CODE = "./hook.sh|hook.sh|python3 hook.py|/usr/bin/python3 hook.py|/bin/sh -c x|exit $X"
_LAUNCHERS = "/usr/bin/make|/opt/hooks/check.sh -q|true; ./x"


@pytest.mark.parametrize("command", [*_WORKSPACE_CODE.split("|"), *_LAUNCHERS.split("|")])
def test_a_pinned_command_that_runs_workspace_code_does_not_widen(command: str) -> None:
    from kiro_crew.hook_event_governance import deciding_agents
    from kiro_crew.sandbox_seals import _default_kiro_hooks_dirs

    fixed = (Path(_default_kiro_hooks_dirs()[0]).resolve() / "check.sh").as_posix() + " -q"
    _task(_pinned(command, fixed))
    assert deciding_agents(_AGENT, "user", command) == ("", _AGENT)
    assert deciding_agents(_AGENT, "user", fixed) == (_AGENT,)
    for arg, widens in (("/work/repo/test.sh", False), (fixed.split()[0], True)):
        _task(_pinned(f"{fixed} {arg}"))
        assert (deciding_agents(_AGENT, "user", f"{fixed} {arg}") == (_AGENT,)) is widens


def test_no_task_profile_leaves_the_projection_judging_by_the_parents_cover() -> None:
    from kiro_crew.acp.kas_target_hooks import RUN, declared_hooks, hooks_left_out

    stop_only = {"events": {"mode": "allow", "allow": ["Stop"]}}
    _surface({"enabled": True, "scopes": stop_only}, "subagent")
    spec = {"hooks": {"preToolUse": [{"command": "true", "matcher": "fs_write"}]}}
    lead = declared_hooks("lead", spec, origin="user", session_key="subagent:run")
    target = declared_hooks(_AGENT, spec, origin="user", session_key="subagent:run")
    assert hooks_left_out(target, lead[0]) == RUN


def test_a_parent_the_surface_refuses_does_not_cover_a_target_its_profile_allows() -> None:
    from kiro_crew.acp.kas_target_hooks import NOT_FIRED, RUN, declared_hooks, hooks_left_out

    stop_only = {"events": {"mode": "allow", "allow": ["Stop"]}}
    _surface({"enabled": True, "scopes": stop_only}, "subagent")
    _task(_pinned("true"))
    spec = {"hooks": {"preToolUse": [{"command": "true", "matcher": "fs_write"}]}}
    lead = declared_hooks("lead", spec, origin="user", session_key="subagent:run")
    target = declared_hooks(_AGENT, spec, origin="user", session_key="subagent:run")
    assert hooks_left_out(target, lead[0]) == NOT_FIRED
    _surface({"enabled": True}, "subagent")
    lead = declared_hooks("lead", spec, origin="user", session_key="subagent:run")
    assert hooks_left_out(target, lead[0]) == RUN
