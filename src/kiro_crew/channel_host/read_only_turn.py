"""A read-only answer for a listed Slack sender the owner has granted nothing.

A Bot's own Slack app hears the people its ``allow_senders`` lists. The owner's own
message, a Member's, and one from a guest the owner gave permission lines starts a
turn in the Bot's chat that follows the chat's approval settings
(:func:`kiro_crew.channel_host.boot.start_channel_host`). Every other listed person
gets chat and file reads only (docs/decisions, "a listed slack sender the owner
granted nothing gets chat and file reads only"): their message never runs in the
Bot's chat. It runs here, in a session of its own that is destroyed after the
answer, under the side chat's read-only posture, and the gateway posts the answer
text in the message's thread through the Bot's own server. The message is taken
from the server only once that answer is posted (:func:`deliver`).

Why a session of its own, and not a mark on a turn of the Bot's chat: a tool the
Bot's spec pre-allows (``allowedTools``, a server's ``autoApprove``) is run by the
harness with no permission request, so no gate of Kiro Crew's sees it
(``platform.governance.may_skip_gate``). This session runs the derived spec with
every such grant emptied (``dashboard.side_readonly_spec``), or the harness's own
read-only session shape, and ``ToolApprovalPolicy.READ_ONLY`` answers every
request that reaches the gate: a call proven read-only runs, every other is
refused, with no card. The Bot's channel tools are not in it, so the model cannot
post; only the answer text is posted, by this module. The Bot's own chat, its
grants and its turns are untouched.

shortcut: the answer sees only the message, not the Bot's chat history, and is not
written to the Bot's chat; give it the recent conversation and a transcript row if
a guest's exchanges need to be read back there.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kiro_crew.dashboard.state import DashboardState

logger = logging.getLogger(__name__)

#: What the model reads before the sender's line, so it answers as it may.
GUEST_NOTE = (
    "[Read-only sender] The owner has given this Slack sender no access beyond chat. "
    "Answer in plain text and read files if that helps; you cannot change anything, "
    "run commands, open pull requests or send messages for them. Your answer text is "
    "posted in their thread for you.\n"
)
#: Posted when the read-only session cannot run, so the sender is not left waiting.
FAILED_TEXT = "I could not answer this one. The owner can see why in Kiro Crew."
#: The longest answer posted; the server splits a long one into several posts.
ANSWER_MAX = 12_000
#: Ends an answer cut at :data:`ANSWER_MAX`, within it, so the sender knows.
CUT_NOTE = "\n\n(The rest of this answer was cut: it was too long to post.)"

#: The answers being made, held so a running one is not collected.
_running: set[asyncio.Task[None]] = set()

Post = Callable[[str], Awaitable[bool]]


async def _plan(cfg: Any, slot_agent: str, project: str | None) -> tuple[str | None, Any, dict]:
    """The agent, approval policy and session options of a read-only session.

    The confinement a reply thread on a Bot's chat runs under
    (``dashboard.chat_threads.read_only_plan``, the one map of harness to read-only
    shape). A harness with none is refused (``LookupError``): it may run a native
    tool without a permission request, which no policy here can stop.
    """
    from kiro_crew.config.loader import resolve_agent_bindings
    from kiro_crew.dashboard.chat_threads import read_only_plan
    from kiro_crew.llm_helpers import ToolApprovalPolicy

    backend = cfg.agent.acp_backend

    def resolve() -> Any:
        # Off the loop: a named memory store resolves its paths. A StopIteration
        # cannot cross a thread's future, so it is named here instead.
        try:
            return resolve_agent_bindings(
                cfg, slot_agent or None, project, validate_memory_files=False
            )
        except StopIteration as exc:
            raise LookupError(f"Bot {slot_agent!r} does not resolve") from exc

    bindings = await asyncio.to_thread(resolve)
    if slot_agent and not bindings.requested_resolved:
        # The Bot does not resolve: never answer as the default agent.
        raise LookupError(f"Bot {slot_agent!r} does not resolve")
    plan = await read_only_plan(backend, bindings.kiro_agent or slot_agent or None, project)
    if plan is None:
        raise LookupError(f"harness {backend!r} has no read-only session")
    return plan.agent, ToolApprovalPolicy.READ_ONLY, dict(plan.options)


async def answer(state: "DashboardState", slot: Any, text: str) -> str:
    """The read-only session's answer to *text*, for the Bot whose chat is *slot*.

    Raises when the session cannot run; never posts.
    """
    from kiro_crew.channel_spec_hooks import SessionSpecGate
    from kiro_crew.config.loader import KiroCrewConfig
    from kiro_crew.dashboard.chat_threads import thread_session_key
    from kiro_crew.llm_helpers import stream_and_collect
    from kiro_crew.platform.context import redact_via_context
    from kiro_crew.start_priority import StartPriority

    cfg = await asyncio.to_thread(KiroCrewConfig.load)
    project: Optional[str] = slot.project or None
    slot_agent = slot.agent or ""
    agent, policy, options = await _plan(cfg, slot_agent, project)
    if slot.is_restricted:
        options["include_memory"] = False
    # The ``thread:`` prefix: a stateless session the SEL names as a thread's.
    session_key = thread_session_key(slot.key, f"channel-{uuid.uuid4().hex}")
    hooks = state.context_builder.hooks if state.context_builder is not None else None
    provider, _new, _resumed = await state.sessions.get_or_create(
        session_key,
        agent=agent,
        cwd=project,
        start_priority=StartPriority.BACKGROUND,
        **options,
    )
    try:
        raw = await stream_and_collect(
            provider,
            GUEST_NOTE + text,
            approval_policy=policy,
            hooks=hooks,
            session_key=session_key,
            agent=slot_agent or "kirocrew",
            app=getattr(slot, "_app", "") or "",
            spec_hooks=SessionSpecGate(provider, session_key),
        )
    finally:
        try:
            state.sessions.release(session_key)
            await state.sessions.destroy(session_key)
        except Exception:
            logger.debug("channel host: read-only session %s not ended", session_key, exc_info=True)
    # The active credential policy's redaction, a companion's extra patterns too.
    reply = redact_via_context(raw or "")
    if len(reply) > ANSWER_MAX:
        reply = reply[: ANSWER_MAX - len(CUT_NOTE)] + CUT_NOTE
    return reply


async def _make(
    get_state: Callable[[], Optional["DashboardState"]], session_key: str, text: str
) -> str:
    """The answer to post: the session's text, or :data:`FAILED_TEXT` when it failed."""
    from kiro_crew.channel_host.deliver import _resolve_slot

    try:
        state = get_state()
        slot = None if state is None else await _resolve_slot(state, session_key)
        if state is None or slot is None:
            raise LookupError(f"session {session_key!r} is not open")
        return await answer(state, slot, text) or FAILED_TEXT
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("channel host: read-only answer for %s failed", session_key, exc_info=True)
        return FAILED_TEXT


async def _post(post: Post, reply: str, session_key: str) -> bool:
    try:
        if await post(reply):
            return True
        logger.warning("channel host: read-only answer for %s not posted", session_key)
    except Exception:
        logger.warning(
            "channel host: read-only answer for %s not posted", session_key, exc_info=True
        )
    return False


Key = tuple[str, str, str, str]
#: The answers being made, by ``(server, receiving bot, session key, digest of the
#: event id)``: the Bot slot each holds. Keyed by the server and its bot, since two
#: entries of one account can reach one Bot with one event id and each posts through
#: its own app; by the session too, since two Bots of one server see one event id;
#: and by a digest, so a server's long id costs no more than a short one.
_by_event: dict[Key, str] = {}
#: Answers made and not posted yet, with the posts tried: posted again, never made
#: again, so a refused post costs no new session. Bounded: an entry whose event the
#: inbox dropped is never asked for again, so the oldest go first.
_pending: dict[Key, tuple[str, int]] = {}
_PENDING_MAX = 64
#: Messages whose answer was posted, waiting for the shim's next try to take them.
#: Bounded: an entry the shim never asks for again is dropped.
_answered: dict[Key, None] = {}
_ANSWERED_MAX = 512
#: How often an answer is posted before the message is taken without it: a post the
#: server keeps refusing (the Bot may not post) must not hold the Bot's later events.
POST_TRIES = 3


def _key(server: str, bot: str, session_key: str, event_id: str) -> Key:
    digest = hashlib.sha256(event_id.encode("utf-8", "replace")).hexdigest()
    return server, bot, session_key, digest


def owns(server: str, bot: str, session_key: str, event_id: str) -> bool:
    """Whether the message *event_id* that *bot* of *server* received for
    *session_key* is on the read-only path now.

    Once it is (its answer being made, waiting to be posted, or posted and not yet
    taken), it stays there until the shim takes it, whatever the records say since:
    a grant made meanwhile must not deliver it a second time, to the Bot's chat.
    """
    key = _key(server, bot, session_key, event_id)
    return key in _by_event or key in _pending or key in _answered


def _wait(key: Key, reply: str, tries: int) -> None:
    _pending[key] = (reply, tries)
    while len(_pending) > _PENDING_MAX:
        dropped = next(iter(_pending))
        _pending.pop(dropped, None)
        logger.warning("channel host: a read-only answer for %s dropped unposted", dropped[2])


def _taken(key: Key) -> None:
    _answered[key] = None
    while len(_answered) > _ANSWERED_MAX:
        _answered.pop(next(iter(_answered)), None)


async def deliver(
    get_state: Callable[[], Optional["DashboardState"]],
    session_key: str,
    event_id: str,
    text: str,
    post: Post,
    *,
    server: str,
    bot: str,
) -> bool:
    """Answer *text* read-only for the Bot of *session_key*; True once it is posted.

    *server* and *bot* name the Slack entry and its bot that received the message:
    each entry posts its own answer and takes only its own.

    The message is taken only after its answer (or the failure line) is posted, so a
    gateway stop mid-answer leaves it for the shim to deliver again. Until then each
    try answers False and the shim holds the Bot's later events behind it. A paused,
    closing or busy Bot holds it as ``deliver_to_session`` holds a message, and one
    Bot answers one such message at a time. An answer the server does not take is
    posted again on the next tries, :data:`POST_TRIES` in all, then the message is
    taken without it and the loss is logged.
    shortcut: a stop after the post and before the shim's next try posts the answer
    again on restart; record the post durably if a second copy matters.
    """
    key = _key(server, bot, session_key, event_id)
    if key in _answered:
        _answered.pop(key, None)
        return True
    if key in _by_event:
        return False
    from kiro_crew.channel_host.deliver import _resolve_slot

    state = get_state()
    slot = None if state is None else await _resolve_slot(state, session_key)
    if slot is None or slot.running or _held(slot):
        return False
    if key in _pending:
        reply, tries = _pending.pop(key)
        if await _post(post, reply, session_key):
            return True
        if tries + 1 >= POST_TRIES:
            logger.warning(
                "channel host: read-only answer for %s dropped after %d posts",
                session_key,
                tries + 1,
            )
            return True
        _wait(key, reply, tries + 1)
        return False
    if slot.key in _by_event.values():
        return False
    _by_event[key] = slot.key

    async def run() -> None:
        try:
            reply = await _make(get_state, session_key, text)
            now = get_state()
            if now is None or _held(await _resolve_slot(now, session_key)):
                # Paused or closed while the answer was made: kept, and posted by a
                # later try once the Bot is let go, as a waiting post is.
                _wait(key, reply, 0)
            elif await _post(post, reply, session_key):
                _taken(key)
            else:
                _wait(key, reply, 1)
        finally:
            _by_event.pop(key, None)

    task = asyncio.get_running_loop().create_task(run(), name="channel-read-only-answer")
    _running.add(task)
    task.add_done_callback(_running.discard)
    return False


def _held(slot: Any) -> bool:
    """Whether *slot* holds the Bot's messages: gone, closing or paused."""
    from kiro_crew import crew_pause

    return slot is None or bool(slot.is_closing) or crew_pause.holds_slot(slot)


def reset() -> None:
    """Forget every answer in flight, waiting to be posted, and posted (tests)."""
    _by_event.clear()
    _pending.clear()
    _answered.clear()
