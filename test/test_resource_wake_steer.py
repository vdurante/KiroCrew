"""Opt-in ``steer`` resource subscriptions.

A subscription made with ``steer=True`` steers its wake into the session's running
turn as an automation wake, charging no loop cycle. An idle session starts a turn
as before, and a subscription without the flag is unchanged. A steer that does not
land, a Stop's included, is queued as an unflagged wake is while the turn runs, and
refunded and owed once the turn has ended; and a resubscribe that omits the flag
keeps the saved choice.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from chat_test_helpers import _make_state
from steer_requeue_helpers import _running_slot

from kiro_crew.agent_sdk.steer_origin import STEER_ORIGIN_AUTOMATION
from kiro_crew.config.integration_sections import McpResourceSubscriptionsConfig
from kiro_crew.context_assembly.replay import is_steered_wake
from kiro_crew.dashboard import chat_delivery, chat_runner
from kiro_crew.dashboard import resource_wakes as rw
from kiro_crew.dashboard import session_deliver
from kiro_crew.dashboard.chat_regenerate import opens_turn_without_person
from kiro_crew.dashboard.chat_runner import _requeue_unconsumed_steers
from kiro_crew.dashboard.chat_turn.queue_drain import _RECOVERED_WAKE_KEY
from kiro_crew.dashboard.chat_turn.steer_queue import (
    _actor_for_queue_items,
    _drop_stale_resource_wakes,
    _steered_wake,
)
from kiro_crew.dashboard.chat_utils_injected_rows import (
    AUTOMATION_STEER_META,
    RESOURCE_WAKE_KIND,
)
from kiro_crew.dashboard.deny_override import turn_follows_chat_mode
from kiro_crew.dashboard.state import WEBHOOK_WAKE_PREFIX
from kiro_crew.history import HUMAN_TURN_META_KEY
from kiro_crew.mcp_gateway import resource_subscriptions as rs
from kiro_crew.mcp_gateway.resource_subscription_store import (
    HolderRecord,
    ResourceSubscriptionStore,
    SubscriptionMeta,
)
from kiro_crew.mcp_gateway.resource_subscriptions import (
    EVENT_MAY_HAVE_CHANGED,
    EVENT_UPDATED,
    ResourceEvent,
    ResourceSubscriptionService,
)

SESSION = "dashboard:steer-tab"
SLOT = "steer-tab"
SERVER = "fake"
URI = "crux://reviews/CR-11"
SUB_ID = "rsub_00000000000000a1"
DAY = "2026-12-20"
WAKE_TEXT = f"{WEBHOOK_WAKE_PREFIX} resource {URI} changed"


@pytest.fixture(autouse=True)
def _no_active_service() -> Iterator[None]:
    rs._UNRETIRED.clear()
    yield
    rs.set_active_service(None)
    rs._UNRETIRED.clear()


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr("kiro_crew.dashboard.state.config_dir", lambda: tmp_path)
    st = _make_state(tmp_path)
    st.broadcast_ws = MagicMock()
    st.notify = MagicMock()
    return st


@pytest.fixture
def turns() -> Iterator[list[str]]:
    texts: list[str] = []

    def _run_chat(_state: Any, _slot: Any, text: str, **_kw: Any) -> MagicMock:
        texts.append(text)
        return MagicMock(name="turn-coro")

    with (
        patch("kiro_crew.dashboard.chat_runner._run_chat", _run_chat),
        patch("kiro_crew.dashboard.turn_dispatch.spawn_guarded_turn", return_value=MagicMock()),
    ):
        yield texts


async def _service(tmp_path: Path, *, steer: bool) -> ResourceSubscriptionService:
    store = ResourceSubscriptionStore(tmp_path / "subs.json")
    store.put(
        HolderRecord(
            session_key=SESSION,
            channel_id="",
            server=SERVER,
            register={"server_name": SERVER},
            initialize={},
            uris=[URI],
            subscriptions={
                URI: SubscriptionMeta(id=SUB_ID, instruction="Read it.", wake_day=DAY, steer=steer)
            },
        )
    )
    off = McpResourceSubscriptionsConfig(enabled=False)
    service = ResourceSubscriptionService(
        store=store, socket_path=lambda: None, sink=rs.RecordingSink(), settings=lambda: off
    )
    await service.start()
    rs.set_active_service(service)
    return service


async def _one_window(service: ResourceSubscriptionService, state: Any) -> None:
    async def _no_wait(_secs: float) -> None:
        return None

    dispatcher = rw.ResourceWakeDispatcher(
        service, lambda: state, today=lambda: DAY, sleep=_no_wait
    )
    dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
    tasks = dispatcher.window_tasks()
    assert tasks
    await asyncio.wait_for(asyncio.gather(*tasks), 30)
    await dispatcher.close()


def test_steer_round_trips_through_the_store_and_defaults_off() -> None:
    assert SubscriptionMeta.from_json(SubscriptionMeta(id=SUB_ID, steer=True).to_json()).steer
    assert SubscriptionMeta.from_json({"id": SUB_ID}).steer is False
    assert SubscriptionMeta.from_json({"id": SUB_ID, "steer": "yes"}) is None


@pytest.mark.asyncio
async def test_flag_off_a_busy_session_still_queues_the_wake(
    tmp_path: Path, state: Any, turns: list[str]
) -> None:
    service = await _service(tmp_path, steer=False)
    slot = _running_slot(state, SLOT)
    steer = MagicMock()
    with patch.object(chat_delivery, "steer_into_running_turn", steer):
        await _one_window(service, state)
    steer.assert_not_called()
    (entry,) = slot._queue
    assert entry["kind"] == RESOURCE_WAKE_KIND


@pytest.mark.asyncio
async def test_steer_when_busy_steers_the_wake_into_the_running_turn(
    tmp_path: Path, state: Any, turns: list[str]
) -> None:
    service = await _service(tmp_path, steer=True)
    slot = _running_slot(state, SLOT)
    seen: list[str] = []

    async def _steer(_state: Any, _slot: Any, text: str, **kw: Any) -> str:
        assert kw["user_origin"] is False
        seen.append(text)
        return chat_delivery.STEER_STEERED

    with patch.object(chat_delivery, "steer_into_running_turn", _steer):
        await _one_window(service, state)
    (text,) = seen
    assert text.startswith(WEBHOOK_WAKE_PREFIX)
    assert slot._queue == []
    assert turns == []
    meta = service.subscription(SESSION, SERVER, URI)
    assert meta is not None and meta.wakes == 1


@pytest.mark.asyncio
async def test_steer_when_idle_starts_a_turn_as_before(
    tmp_path: Path, state: Any, turns: list[str]
) -> None:
    service = await _service(tmp_path, steer=True)
    state.get_or_create_slot(SLOT)
    steer = MagicMock()
    with patch.object(chat_delivery, "steer_into_running_turn", steer):
        await _one_window(service, state)
    steer.assert_not_called()
    assert [t for t in turns if t.startswith(WEBHOOK_WAKE_PREFIX)]


def _steer_client(on_steer: Any = None) -> MagicMock:
    client = MagicMock()
    client.supports_steer = True
    client.steer = on_steer or AsyncMock(return_value=True)
    return client


async def _deliver_steered(state: Any, slot: Any) -> str:
    return await session_deliver.deliver(
        state,
        slot,
        WAKE_TEXT,
        session_deliver.resource(SERVER, SUB_ID, steer=True),
        admission={},
    )


def _dispatcher(service: ResourceSubscriptionService, state: Any) -> rw.ResourceWakeDispatcher:
    async def _no_wait(_secs: float) -> None:
        return None

    return rw.ResourceWakeDispatcher(service, lambda: state, today=lambda: DAY, sleep=_no_wait)


async def _settle(dispatcher: rw.ResourceWakeDispatcher) -> None:
    for _ in range(5):
        tasks = dispatcher.window_tasks() + list(dispatcher._tasks)
        if not tasks:
            return
        await asyncio.wait_for(asyncio.gather(*tasks), 30)


class TestSteeredAsAnAutomationWake:
    """A steered resource wake rides the automation steer arm and charges no loop."""

    @pytest.mark.asyncio
    async def test_the_steered_row_is_a_steered_nudge_naming_no_loop(self, state: Any) -> None:
        slot = _running_slot(state, SLOT)
        slot._acp_client = _steer_client()

        assert await _deliver_steered(state, slot) == session_deliver.DELIVERED_STEERED

        (row,) = [m for m in slot.messages if m.get("content") == WAKE_TEXT]
        assert row["role"] == "nudge"
        assert row["meta"]["nudge"] == {"cycle": 0, "loop_id": f"resource:{SUB_ID}"}
        assert row["meta"]["steer"] is True
        assert HUMAN_TURN_META_KEY not in row["meta"]
        events = [c.args[0] for c in state.broadcast_ws.call_args_list]
        assert "steer_push" not in events, "a steer_push is drawn as the person's bubble"
        assert slot._acp_client.steer.await_args.kwargs == {"origin": STEER_ORIGIN_AUTOMATION}
        # The turn that takes it charges no loop cycle: no config generation rides it.
        assert _steered_wake(slot._steer_automation[WAKE_TEXT]) is None

    @pytest.mark.asyncio
    async def test_the_steered_row_opens_no_turn_for_regenerate(self, state: Any) -> None:
        slot = _running_slot(state, SLOT)
        slot._acp_client = _steer_client()
        assert await _deliver_steered(state, slot) == session_deliver.DELIVERED_STEERED

        (row,) = [m for m in slot.messages if m.get("content") == WAKE_TEXT]
        assert is_steered_wake(row)
        assert not opens_turn_without_person(row)

    @pytest.mark.asyncio
    async def test_a_requeued_steer_queues_as_the_resource_wake_it_was(
        self, tmp_path: Path, state: Any
    ) -> None:
        service = await _service(tmp_path, steer=True)
        slot = _running_slot(state, SLOT)
        slot._acp_client = _steer_client()
        assert await _deliver_steered(state, slot) == session_deliver.DELIVERED_STEERED
        state.broadcast_ws.reset_mock()

        _requeue_unconsumed_steers(state, slot)

        (entry,) = slot._queue
        assert entry["content"] == WAKE_TEXT
        assert entry["kind"] == RESOURCE_WAKE_KIND
        assert entry["meta"]["resourceSubscription"] == SUB_ID
        assert entry["meta"]["resourceServer"] == SERVER
        assert AUTOMATION_STEER_META not in entry["meta"]
        assert _RECOVERED_WAKE_KEY not in entry
        assert entry.get("_directive_user_origin") is not True
        assert _actor_for_queue_items([entry]) == "resource"
        assert rw.queued_wake(slot, SUB_ID)
        (push,) = [
            c.args[1] for c in state.broadcast_ws.call_args_list if c.args[0] == "queue_push"
        ]
        assert push["meta"]["kind"] == RESOURCE_WAKE_KIND

        _drop_stale_resource_wakes(state, slot)
        assert slot._queue == [entry], "a live subscription keeps its wake"
        assert await service.unsubscribe(SESSION, SERVER, URI)
        _drop_stale_resource_wakes(state, slot)
        assert slot._queue == []


class TestRequeuedSteeredWakeShowsOnce:
    """A requeued steered wake's ``nudge`` row is retired when its entry leaves the queue."""

    @staticmethod
    async def _steer_then_requeue(tmp_path: Path, state: Any) -> tuple[Any, Any, dict]:
        service = await _service(tmp_path, steer=True)
        state.subagents = None
        slot = _running_slot(state, SLOT)
        slot._acp_client = _steer_client()
        assert await _deliver_steered(state, slot) == session_deliver.DELIVERED_STEERED
        _requeue_unconsumed_steers(state, slot)
        slot.append("stop_event", "Stopped", "msg msg-stop", meta={"kind": "stop_event"})
        slot.task = None
        (old,) = [m for m in slot.messages if m.get("role") == "nudge"]
        assert old["meta"]["steerState"] == "requeued"
        assert slot._queue[0]["meta"]["requeued_steer_row_mid"] == old["meta"]["mid"]
        return service, slot, old

    @pytest.mark.asyncio
    async def test_the_drain_supersedes_the_requeued_nudge_row(
        self, tmp_path: Path, state: Any
    ) -> None:
        _service, slot, old = await self._steer_then_requeue(tmp_path, state)

        with (
            patch.object(chat_runner, "spawn_guarded_turn", return_value=MagicMock()),
            patch.object(chat_runner, "_run_chat", MagicMock()),
        ):
            assert await chat_runner._start_next_queued_turn(state, slot) is True

        (fresh,) = [
            m for m in slot.messages if m.get("role") == "inject" and m.get("content") == WAKE_TEXT
        ]
        assert fresh["meta"]["injectKind"] == "resource"
        assert old["meta"]["steerState"] == "superseded", "the wake is drawn twice"
        assert old["meta"]["supersededBy"] == fresh["meta"]["mid"]

    @pytest.mark.asyncio
    async def test_an_unsubscribe_retires_the_requeued_nudge_row(
        self, tmp_path: Path, state: Any
    ) -> None:
        service, slot, old = await self._steer_then_requeue(tmp_path, state)
        assert await service.unsubscribe(SESSION, SERVER, URI)

        _drop_stale_resource_wakes(state, slot)

        assert slot._queue == []
        assert old["meta"]["steerState"] == "superseded", "a dropped wake stays drawn"
        assert "supersededBy" not in old["meta"]


class TestSteeredWakeEndsTheChatMode:
    """External resource text steered into a turn is foreign text for the chat mode."""

    @staticmethod
    def _chat_mode_turn(state: Any) -> Any:
        slot = _running_slot(state, SLOT)
        slot._acp_client = _steer_client()
        slot._turn_mode_opener = True
        slot._turn_foreign_steered = slot._others_wrote = False
        assert turn_follows_chat_mode(slot)
        return slot

    @pytest.mark.asyncio
    async def test_a_steered_resource_wake_ends_the_turns_chat_mode(self, state: Any) -> None:
        slot = self._chat_mode_turn(state)
        with patch("kiro_crew.dashboard.deny_override._crew_is_owners_alone", return_value=True):
            assert await _deliver_steered(state, slot) == session_deliver.DELIVERED_STEERED
        assert slot._turn_foreign_steered is True
        assert slot._others_wrote is True
        assert not turn_follows_chat_mode(slot)

    @pytest.mark.asyncio
    async def test_a_work_ledger_wake_keeps_the_turns_chat_mode(self, state: Any) -> None:
        slot = self._chat_mode_turn(state)
        with patch("kiro_crew.dashboard.deny_override._crew_is_owners_alone", return_value=True):
            outcome = await chat_delivery.steer_into_running_turn(
                state, slot, "wake", admission={}, nudge_meta={"cycle": 1, "loop_id": "loop-1"}
            )
        assert outcome == chat_delivery.STEER_STEERED
        assert slot._others_wrote is False
        assert turn_follows_chat_mode(slot)


class TestSteerThatCannotLand:
    @pytest.mark.asyncio
    async def test_a_refused_steer_on_a_running_turn_queues_the_wake(self, state: Any) -> None:
        slot = _running_slot(state, SLOT)
        slot._acp_client = _steer_client(AsyncMock(return_value=False))

        assert await _deliver_steered(state, slot) == session_deliver.DELIVERED_QUEUED
        (entry,) = slot._queue
        assert entry["kind"] == RESOURCE_WAKE_KIND
        assert rw.queued_wake(slot, SUB_ID)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop", ["soft_stop", "interrupt", "force_stop"])
    async def test_a_stop_during_the_steer_of_a_running_turn_queues_the_wake(
        self, state: Any, stop: str
    ) -> None:
        slot = _running_slot(state, SLOT)

        def _stopped(*_a: Any, **_kw: Any) -> bool:
            # Every Stop moves the generation; a soft Stop and a cooperative
            # interrupt keep the registration, a Force Stop discards it.
            slot._stop_generation = int(getattr(slot, "_stop_generation", 0) or 0) + 1
            if stop == "force_stop":
                slot._pending_steers.clear()
                slot._steer_delivery_ids.clear()
                return True
            return False

        slot._acp_client = _steer_client(AsyncMock(side_effect=_stopped))

        assert await _deliver_steered(state, slot) == session_deliver.DELIVERED_QUEUED
        assert rw.queued_wake(slot, SUB_ID)
        rows = [m for m in slot.messages if m.get("content") == WAKE_TEXT]
        assert [m["role"] for m in rows] == ["queued"], "a queued card, no steered row"

    @pytest.mark.asyncio
    async def test_the_dispatcher_refunds_an_unavailable_steer_and_starts_a_turn_later(
        self, tmp_path: Path, state: Any, turns: list[str]
    ) -> None:
        service = await _service(tmp_path, steer=True)
        slot = _running_slot(state, SLOT)
        steered: list[str] = []

        async def _turn_ended(_state: Any, _slot: Any, text: str, **_kw: Any) -> str:
            steered.append(text)
            slot.task = None
            return chat_delivery.STEER_UNAVAILABLE

        dispatcher = _dispatcher(service, state)
        with patch.object(chat_delivery, "steer_into_running_turn", _turn_ended):
            dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
            await _settle(dispatcher)
        await dispatcher.close()
        assert len(steered) == 1
        assert slot._queue == []
        assert [t for t in turns if t.startswith(WEBHOOK_WAKE_PREFIX)]
        meta = service.subscription(SESSION, SERVER, URI)
        assert meta is not None and meta.wakes == 1, "the unavailable steer was refunded"

    @pytest.mark.asyncio
    async def test_a_steer_a_stop_refused_queues_the_wake_charged_once(
        self, tmp_path: Path, state: Any, turns: list[str]
    ) -> None:
        service = await _service(tmp_path, steer=True)
        slot = _running_slot(state, SLOT)
        steered: list[str] = []

        async def _stopped(*_a: Any, **_kw: Any) -> str:
            steered.append("steer")
            # A soft Stop or an interrupt that keeps the turn's queued work.
            slot._stop_generation = int(getattr(slot, "_stop_generation", 0) or 0) + 1
            return chat_delivery.STEER_UNAVAILABLE

        dispatcher = _dispatcher(service, state)
        with patch.object(chat_delivery, "steer_into_running_turn", _stopped):
            dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
            await _settle(dispatcher)
        await dispatcher.close()
        assert len(steered) == 1
        assert rw.queued_wake(slot, SUB_ID) and turns == []
        meta = service.subscription(SESSION, SERVER, URI)
        assert meta is not None and meta.wakes == 1, "charged once, by the queued wake"


class TestAfterAForceStop:
    """A wake a Force Stop discarded mid-steer is owed like any other.

    The Stop ended the turn, so the steer answers ``NOT_DELIVERED``: the queue
    drain holds the owed wake while the Stop is in flight, and once the Stop has
    resolved the next window starts a turn on the stopped chat.
    """

    @staticmethod
    def _force_stop(slot: Any, stop_state: str) -> Any:
        async def _killed(*_a: Any, **_kw: Any) -> str:
            slot.task = None
            slot._stop_generation = int(getattr(slot, "_stop_generation", 0) or 0) + 1
            slot._stop_state = stop_state
            return chat_delivery.STEER_UNAVAILABLE

        return _killed

    @pytest.mark.asyncio
    async def test_the_owed_wake_waits_while_the_stop_is_in_flight(
        self, tmp_path: Path, state: Any, turns: list[str]
    ) -> None:
        service = await _service(tmp_path, steer=True)
        slot = _running_slot(state, SLOT)
        dispatcher = _dispatcher(service, state)
        with patch.object(
            chat_delivery, "steer_into_running_turn", self._force_stop(slot, "killing")
        ):
            dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
            await _settle(dispatcher)
        await dispatcher.close()
        assert turns == []
        assert rw.queued_wake(slot, SUB_ID), "held as a queued card for the next drain"

    @pytest.mark.asyncio
    async def test_the_owed_wake_starts_a_turn_once_the_stop_resolved(
        self, tmp_path: Path, state: Any, turns: list[str]
    ) -> None:
        service = await _service(tmp_path, steer=True)
        slot = _running_slot(state, SLOT)
        dispatcher = _dispatcher(service, state)
        with patch.object(chat_delivery, "steer_into_running_turn", self._force_stop(slot, "idle")):
            dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
            await _settle(dispatcher)
        await dispatcher.close()
        assert [t for t in turns if t.startswith(WEBHOOK_WAKE_PREFIX)]
        meta = service.subscription(SESSION, SERVER, URI)
        assert meta is not None and meta.wakes == 1, "refunded once, charged by the turn"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [EVENT_UPDATED, EVENT_MAY_HAVE_CHANGED])
async def test_an_event_during_a_steer_is_folded_unless_it_may_have_changed(
    tmp_path: Path, state: Any, turns: list[str], kind: str
) -> None:
    service = await _service(tmp_path, steer=True)
    _running_slot(state, SLOT)
    steered: list[str] = []
    dispatcher = _dispatcher(service, state)

    async def _steer(_state: Any, _slot: Any, text: str, **_kw: Any) -> str:
        steered.append(text)
        if len(steered) == 1:
            # A reconnect (may have changed) or a plain update arrives mid-steer.
            dispatcher.handle(ResourceEvent(kind, SESSION, SERVER, URI))
        return chat_delivery.STEER_STEERED

    with patch.object(chat_delivery, "steer_into_running_turn", _steer):
        dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
        await _settle(dispatcher)
    await dispatcher.close()
    if kind == EVENT_UPDATED:
        assert len(steered) == 1, "an ordinary update is covered by the wake in flight"
    else:
        assert len(steered) == 2, "a may-have-changed wake folded in mid-steer stays owed"
        assert rw.KIND_MAY_HAVE_CHANGED in steered[1]


class _Holder:
    def __init__(self) -> None:
        self._uris: list[str] = []
        self.paused_reason = ""
        self.paused_code = ""

    @property
    def uris(self) -> list[str]:
        return list(self._uris)

    async def subscribe(self, uri: str) -> dict:
        if uri not in self._uris:
            self._uris.append(uri)
        return {"jsonrpc": "2.0", "id": "x", "result": {}}

    async def unsubscribe(self, uri: str) -> None:
        self._uris.remove(uri)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_a_resubscribe_that_omits_steer_keeps_the_saved_choice(tmp_path: Path) -> None:
    store = ResourceSubscriptionStore(tmp_path / "subs.json")
    record = HolderRecord(
        session_key=SESSION,
        channel_id="",
        server=SERVER,
        register={"server_name": SERVER},
        initialize={"method": "initialize", "params": {}},
        uris=[],
    )
    store.put(record)
    on = McpResourceSubscriptionsConfig(enabled=True)
    service = ResourceSubscriptionService(
        store=store, socket_path=lambda: None, sink=rs.RecordingSink(), settings=lambda: on
    )
    service._records[record.key] = record
    service._holders[record.key] = _Holder()  # type: ignore[assignment]

    def _steer() -> bool:
        meta = service.subscription(SESSION, SERVER, URI)
        assert meta is not None
        return meta.steer

    assert "result" in await service.subscribe(SESSION, SERVER, URI, instruction="a")
    assert _steer() is False, "a new subscription starts with steer off"
    assert "result" in await service.subscribe(SESSION, SERVER, URI, instruction="b", steer=True)
    assert _steer() is True
    assert "result" in await service.subscribe(SESSION, SERVER, URI, instruction="c")
    assert _steer() is True, "omitted keeps the saved opt-in"
    assert "result" in await service.subscribe(SESSION, SERVER, URI, instruction="d", steer=False)
    assert _steer() is False
    await service.close()


@pytest.mark.asyncio
async def test_a_resubscribe_during_a_steer_keeps_the_new_subscriptions_wake(
    tmp_path: Path, state: Any, turns: list[str]
) -> None:
    service = await _service(tmp_path, steer=True)
    _running_slot(state, SLOT)
    new_id = "rsub_00000000000000b2"
    steered: list[str] = []
    dispatcher = _dispatcher(service, state)

    async def _steer(_state: Any, _slot: Any, text: str, **_kw: Any) -> str:
        steered.append(text)
        if len(steered) == 1:
            # The session resubscribes while the first steer is in flight, and the
            # new subscription's first update arrives before that steer returns.
            record = service._records[(SESSION, SERVER)]
            record.subscriptions[URI] = SubscriptionMeta(id=new_id, wake_day=DAY, steer=True)
            dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
        return chat_delivery.STEER_STEERED

    with patch.object(chat_delivery, "steer_into_running_turn", _steer):
        dispatcher.handle(ResourceEvent(EVENT_UPDATED, SESSION, SERVER, URI))
        await _settle(dispatcher)
    await dispatcher.close()
    assert len(steered) == 2, "the new subscription's first wake must still be delivered"
    assert SUB_ID in steered[0] and new_id in steered[1]


@pytest.mark.asyncio
async def test_a_steer_turned_off_during_the_charge_queues_the_wake(
    tmp_path: Path, state: Any, turns: list[str]
) -> None:
    service = await _service(tmp_path, steer=True)
    slot = _running_slot(state, SLOT)
    charge = service.charge_wake

    async def _charge(*args: Any, **kwargs: Any) -> Any:
        # A re-subscribe with steer=False keeps the id while the charge awaits.
        record = service._records[(SESSION, SERVER)]
        record.subscriptions[URI] = dataclasses.replace(record.subscriptions[URI], steer=False)
        return await charge(*args, **kwargs)

    steer = MagicMock()
    with (
        patch.object(service, "charge_wake", _charge),
        patch.object(chat_delivery, "steer_into_running_turn", steer),
    ):
        await _one_window(service, state)
    steer.assert_not_called()
    (entry,) = slot._queue
    assert entry["kind"] == RESOURCE_WAKE_KIND
