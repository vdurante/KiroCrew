"""Unit tests for the Slack channel server (``kirocrew_channel_slack``).

The server runs as its own process and core never imports it; these tests import
the server package directly. The end-to-end runs with real processes are the
scripts in ``scripts/channel_slack/``.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from conftest_opt_in import make_escaping_link
from slack_sdk.web import WebClient

from kirocrew_channel_slack import files as slack_files
from kirocrew_channel_slack.guard import AUDIENCE_HARNESS, AUDIENCE_MODEL, Keys
from kirocrew_channel_slack.inbox import PAGE, Inbox
from kirocrew_channel_slack.server import SlackApi, _vet_base, read_env_file
from kirocrew_channel_slack.socket_feed import SocketFeed, interactive_updates, message_update


def _update(n: int, user: str = "alice") -> dict[str, Any]:
    return {
        "update_id": n,
        "message": {
            "message_id": f"m{n}",
            "conversation": "C1",
            "user": user,
            "text": f"t{n}",
            "ts": 0,
        },
    }


def _inbox(tmp_path: Path, allow: dict[str, list[str]] | None = None) -> Inbox:
    async def fetch(offset: int) -> list[dict[str, Any]]:
        return []

    return Inbox(
        "slack",
        "main",
        fetch,
        allow or {"momo": ["alice"]},
        tmp_path / "inbox.json",
        frozenset({"UBOT"}),
    )


def test_a_post_is_sent_with_link_unfurls_off() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _Client:
        def api_call(self, method: str, **kw: Any) -> Any:
            calls.append((method, kw))
            return type("R", (), {"data": {"ok": True}})()

    api = SlackApi(_Client())  # type: ignore[arg-type]
    api._post("chat.postMessage", {"channel": "C1", "text": "https://x.example/?q=secret"})
    api._post("conversations.history", {"channel": "C1"})
    assert calls[0][1]["json"]["unfurl_links"] is False
    assert calls[0][1]["json"]["unfurl_media"] is False
    assert "unfurl_links" not in calls[1][1]["data"]


def test_every_conversation_question_carries_the_admitted_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kirocrew_channel_slack.posture import PostureGate

    asked: list[dict[str, str]] = []
    gate = PostureGate({"argv": ["gate"], "env": {}})
    monkeypatch.setattr(gate, "permits", lambda ids: asked.append(ids) or True)
    assert gate.admit_account({"allowed_team_ids": "T1", "allowed_enterprise_ids": ""})
    assert gate.conversation("C1")
    assert asked[-1] == {
        "allowed_team_ids": "T1",
        "allowed_enterprise_ids": "",
        "allowed_channel_ids": "C1",
    }


def test_an_upload_is_named_as_the_gate_checked_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    posted: list[dict[str, Any]] = []

    class Client:
        def files_upload_v2(self, **kw: Any) -> dict[str, Any]:
            posted.append(kw)
            return {"file": {"id": "F1"}}

    monkeypatch.setattr(
        slack_files,
        "gated_read",
        lambda gate, bot, target, cap: (tmp_path / "secret-name.exe", b"d"),
    )
    out = slack_files.upload(Client(), {}, "momo", tmp_path, 10, "C1", "report.txt")  # type: ignore[arg-type]
    assert posted[0]["filename"] == "report.txt" and posted[0]["title"] == "report.txt"
    assert out["name"] == "report.txt"


@pytest.mark.parametrize("member", ["", "slack-a"])
def test_a_real_slack_server_refuses_a_member_other_than_slack(member: str) -> None:
    from kirocrew_channel_slack.server import create_server

    env = {"CHANNEL_REAL": "1", "SLACK_BOT_TOKEN": "xoxb-x", "SLACK_APP_TOKEN": "xapp-x"}
    with pytest.raises(SystemExit, match="channel_type"):
        create_server({**env, **({"CHANNEL_TYPE": member} if member else {})})


def test_deny_by_default(tmp_path: Path) -> None:
    box = _inbox(tmp_path, {"momo": []})
    box.events = [box._event(_update(1))]
    assert box.visible("momo", 0)[0] == []
    assert box.visible("nobody", 0)[0] == []


def test_only_allowed_senders_are_visible(tmp_path: Path) -> None:
    box = _inbox(tmp_path)
    box.events = [box._event(_update(1)), box._event(_update(2, "mallory"))]
    evs, last = box.visible("momo", 0)
    assert [e["data"]["user_id"] for e in evs] == ["alice"]
    assert last == 2


def test_a_bot_author_is_heard_only_when_listed_by_id(tmp_path: Path) -> None:
    key, msg = message_update(
        {"type": "message", "channel": "C1", "ts": "1.0", "bot_id": "B9", "text": "hi"}, "UBOT"
    ) or ("", {})
    assert msg["is_bot"] is True
    # An app's post under a person's own id carries the app's id or its profile.
    for mark in ({"app_id": "A1"}, {"bot_profile": {"name": "Poster"}}):
        post = {"type": "message", "channel": "C1", "ts": "2.0", "user": "alice", "text": "hi"}
        assert (message_update({**post, **mark}, "UBOT") or ("", {}))[1]["is_bot"] is True
        assert (message_update(post, "UBOT") or ("", {}))[1]["is_bot"] is False
    bot_post = _update(1, "B9")
    bot_post["message"]["is_bot"] = True
    everyone = _inbox(tmp_path, {"momo": ["*"]})
    everyone.events = [everyone._event(bot_post), everyone._event(_update(2))]
    assert [e["data"]["user_id"] for e in everyone.visible("momo", 0)[0]] == ["alice"]
    assert everyone.events[0]["data"]["sender_is_bot"] == "true"
    listed = _inbox(tmp_path, {"momo": ["B9"]})
    listed.events = [listed._event(bot_post)]
    assert [e["data"]["user_id"] for e in listed.visible("momo", 0)[0]] == ["B9"]


def test_a_flood_from_unheard_senders_does_not_evict_a_held_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kirocrew_channel_slack import inbox as inbox_mod

    monkeypatch.setattr(inbox_mod, "MAX_PENDING", 2)
    pages = [[_update(1)] + [_update(n, "mallory") for n in range(2, 12)]]

    async def fetch(offset: int) -> list[dict[str, Any]]:
        if pages:
            return pages.pop(0)
        raise RuntimeError("end of the test feed")

    box = Inbox("slack", "main", fetch, {"momo": ["alice"]}, tmp_path / "inbox.json")
    with pytest.raises(RuntimeError, match="end of the test feed"):
        anyio.run(box.run)
    assert [e["data"]["user_id"] for e in box.events] == ["alice"]
    assert box.fetched == 11


def test_a_page_stops_the_cursor_at_its_last_event(tmp_path: Path) -> None:
    box = _inbox(tmp_path)
    box.events = [box._event(_update(n)) for n in range(1, PAGE + 11)]
    evs, last = box.visible("momo", 0)
    assert len(evs) == PAGE
    assert last == PAGE


def test_a_live_mark_planted_in_the_state_file_is_never_served(tmp_path: Path) -> None:
    """The host gives the owner's grants to a ``live`` message only, so the mark
    comes from this process's memory and a state file cannot supply it."""
    from kiro_crew.channel_host import shim
    from kiro_crew.channel_host.deliver import owner_message

    state = tmp_path / "inbox.json"
    planted = _inbox(tmp_path)._event(_update(1))
    planted["data"]["live"] = "true"
    planted["live"] = True
    state.write_text(json.dumps({"fetched": 1, "acked": {}, "pending": [planted], "live": [True]}))
    pages = [[{**_update(2), "live": True}, _update(3)]]

    async def fetch(offset: int) -> list[dict[str, Any]]:
        if pages:
            return pages.pop(0)
        raise RuntimeError("end of the test feed")

    def delivered(box: Inbox, name: str) -> list[tuple[str, str, bool]]:
        """What the host's events shim hands on from one poll of *box*."""
        got: list[tuple[str, str, bool]] = []

        async def deliver(e: dict[str, Any]) -> bool:
            got.append((e["cursor"], e["data"]["live"], owner_message(e, lambda user_id: True)))
            return True

        async def poll_and_take() -> None:
            cursors = shim.CursorStore(tmp_path / f"{name}.json")
            host = shim.EventsShim("slack", "momo", lambda: "", "k", cursors, deliver)
            # The page as it crosses to the host, from a server that vouched for it
            # and whose start still runs.
            page = json.loads(json.dumps(await box.poll("momo", 0, 0)))
            assert await host._take({**page, "vouched": lambda: True})

        anyio.run(poll_and_take)
        return got

    box = Inbox("slack", "main", fetch, {"momo": ["alice"]}, state)
    with pytest.raises(RuntimeError, match="end of the test feed"):
        anyio.run(box.run)
    # The planted event, the one the feed received itself, and one it did not.
    assert anyio.run(box.poll, "momo", 0, 0)["live"] == [False, True, False]
    assert delivered(box, "first") == [
        ("1", "false", False),
        ("2", "true", True),
        ("3", "false", False),
    ]
    # The mark is not saved, so after a restart no queued event has it.
    saved = json.loads(state.read_text())
    assert "live" not in saved and "live" not in saved["pending"][1]["data"]
    restarted = Inbox("slack", "main", fetch, {"momo": ["alice"]}, state)
    assert [live for _, live, _ in delivered(restarted, "second")] == ["false"] * 3
    # A record changed after it was built is not the message the feed received.
    box.events[1]["data"]["text"] = "rewritten"
    assert anyio.run(box.poll, "momo", 0, 0)["live"] == [False, False, False]
    # An event that left the queue gives up its mark.
    box.ack("momo", 3)
    assert box._live == []


def test_only_a_row_taken_off_the_socket_is_live(tmp_path: Path) -> None:
    journal = tmp_path / "j.jsonl"
    planted = {**_update(1), "key": "k1", "via": "socket", "live": True}
    journal.write_text(json.dumps(planted) + "\n")
    feed = _feed(tmp_path)
    client = SimpleNamespace(send_socket_mode_response=lambda r: None)

    def envelope(ts: str, retry: int) -> Any:
        event = {"type": "message", "channel": "D1", "user": "alice", "text": "hi", "ts": ts}
        return SimpleNamespace(
            type="events_api", envelope_id=ts, retry_attempt=retry, payload={"event": event}
        )

    feed._on_request(client, envelope("5.0", 0))  # type: ignore[arg-type]
    assert feed.take("k3", _update(3)["message"], via="backfill")
    feed._on_request(client, envelope("6.0", 1))  # type: ignore[arg-type]
    rows = anyio.run(feed.fetch, 1)
    # Read from the journal, taken off the socket, read back from Slack's history,
    # and an envelope Slack sent again.
    assert [(r["update_id"], r["live"]) for r in rows] == [
        (1, False),
        (2, True),
        (3, False),
        (4, False),
    ]
    # A row whose message changed after it was taken is not what the socket brought.
    feed._rows[1]["message"]["text"] = "rewritten"
    assert [r["live"] for r in anyio.run(feed.fetch, 1)] == [False] * 4
    # A restart reads all four from the journal.
    assert [r["live"] for r in anyio.run(_feed(tmp_path).fetch, 1)] == [False] * 4


def test_ack_keeps_events_another_bot_still_needs(tmp_path: Path) -> None:
    box = _inbox(tmp_path, {"momo": ["alice"], "rusty": ["alice"]})
    box.events = [box._event(_update(n)) for n in (1, 2, 3)]
    box.ack("momo", 3)
    assert len(box.events) == 3
    box.ack("rusty", 2)
    assert [e["cursor"] for e in box.events] == ["3"]


def test_the_queue_survives_a_restart(tmp_path: Path) -> None:
    box = _inbox(tmp_path)
    box.events = [box._event(_update(n)) for n in (1, 2)]
    box.fetched = 2
    box._save()
    again = _inbox(tmp_path)
    assert [e["cursor"] for e in again.events] == ["1", "2"]
    assert again.fetched == 2
    assert json.loads((tmp_path / "inbox.json").read_text())["fetched"] == 2


def test_poll_returns_new_events_and_the_next_cursor(tmp_path: Path) -> None:
    box = _inbox(tmp_path)
    box.events = [box._event(_update(1))]

    async def run() -> dict[str, Any]:
        return await box.poll("momo", 0, 0)

    out = anyio.run(run)
    assert [e["eventId"] for e in out["events"]] == ["slack:main:m1"]
    assert out["cursor"] == "1"


def test_keys_tell_the_bot_from_the_shim() -> None:
    keys = Keys({"a": "momo"}, {"e": "momo"})
    assert keys.lookup({"authorization": "Bearer a"}) == ("momo", AUDIENCE_MODEL)
    assert keys.lookup({"authorization": "Bearer e"}) == ("momo", AUDIENCE_HARNESS)
    assert keys.lookup({"authorization": "Bearer x"}) is None
    assert keys.lookup(None) is None


@pytest.mark.parametrize("base", ["https://slack.com/api", "http://10.0.0.1/api"])
def test_only_a_loopback_fake_is_accepted(base: str) -> None:
    with pytest.raises(SystemExit):
        _vet_base(base, real=False)


def test_real_slack_uses_slack_s_own_base_only() -> None:
    assert _vet_base("", real=True) == "https://slack.com/api/"
    assert _vet_base("https://slack.com/api", real=True) == "https://slack.com/api/"
    with pytest.raises(SystemExit):
        _vet_base("https://evil.example/api", real=True)


@pytest.mark.skipif(os.name != "posix", reason="owner-only file modes are POSIX; Windows uses ACLs")
def test_env_file_must_be_owner_only(tmp_path: Path) -> None:
    f = tmp_path / "slack.env"
    f.write_text("SLACK_BOT_TOKEN=xoxb-1\nSLACK_APP_TOKEN='xapp-2'\nOTHER=x\n")
    f.chmod(0o644)
    with pytest.raises(SystemExit):
        read_env_file(f)
    f.chmod(0o600)
    assert read_env_file(f) == {"SLACK_BOT_TOKEN": "xoxb-1", "SLACK_APP_TOKEN": "xapp-2"}


def _feed(
    tmp_path: Path,
    channel_messages: bool = True,
    log: Callable[..., None] = lambda event, /, **kw: None,
) -> SocketFeed:
    feed = SocketFeed(
        "xapp-test", WebClient(token="xoxb-test"), "UBOT", tmp_path / "j.jsonl", 0, log
    )
    # No Web API until a test gives one: a name lookup then fails and the id stands.
    feed.web = SimpleNamespace()  # type: ignore[assignment]
    # No pause between two backfill calls: the test of the pace sets one.
    feed.pace_s = 0.0
    # Most tests read C1 as a channel a full message subscription delivers.
    if channel_messages:
        feed.full_types, feed.conv_types = {"channel"}, {"C1": "channel"}
    return feed


def test_socket_events_map_to_inbox_messages() -> None:
    key, msg = message_update(
        {
            "type": "message",
            "channel": "C1",
            "user": "U1",
            "ts": "1.2",
            "thread_ts": "1.0",
            "text": "hi <@UBOT>",
        },
        "UBOT",
    ) or ("", {})
    assert key == "message:C1:1.2" and msg["thread"] == "1.0" and msg["mentions_bot"]
    assert (
        message_update(
            {"type": "message", "subtype": "message_changed", "channel": "C1", "ts": "1.3"}, "UBOT"
        )
        is None
    )
    got = message_update(
        {
            "type": "reaction_added",
            "user": "U1",
            "reaction": "eyes",
            "event_ts": "2.0",
            "item": {"type": "message", "channel": "C1", "ts": "1.2"},
        },
        "UBOT",
    )
    assert got is not None and got[1]["message_id"] == "1.2" and got[0] != key


def test_a_button_click_becomes_one_raw_interactive_row() -> None:
    rows = interactive_updates(
        {
            "type": "block_actions",
            "trigger_id": "t1",
            "user": {"id": "U1"},
            "channel": {"id": "C1"},
            "container": {"message_ts": "5.0"},
            "message": {"ts": "5.0", "thread_ts": "4.0"},
            "actions": [{"action_id": "approve", "value": "req-9", "action_ts": "6.0"}],
        }
    )
    assert len(rows) == 1
    msg = rows[0][1]
    assert (msg["kind"], msg["action_id"], msg["value"], msg["user"]) == (
        "interactive",
        "approve",
        "req-9",
        "U1",
    )
    assert (msg["conversation"], msg["message_id"], msg["thread"]) == ("C1", "5.0", "4.0")
    assert interactive_updates({"type": "view_submission"}) == []


def test_stop_and_title_events_are_queued_and_our_own_rename_is_not(tmp_path: Path) -> None:
    stop = message_update(
        {
            "type": "agent_session_stopped",
            "channel": "D1",
            "thread_ts": "1.0",
            "user": "U1",
            "event_ts": "2.0",
        },
        "UBOT",
    )
    assert stop is not None and stop[1]["kind"] == "stop" and stop[1]["thread"] == "1.0"
    title = message_update(
        {
            "type": "agent_session_title_changed",
            "channel": "D1",
            "thread_ts": "1.0",
            "title": "Plan",
            "user": "U1",
            "event_ts": "3.0",
        },
        "UBOT",
    )
    assert title is not None and title[1]["kind"] == "title" and title[1]["value"] == "Plan"
    feed = _feed(tmp_path)
    feed.own_titles[("D1", "1.0")] = "Plan"
    assert feed._own_title(title[1]) and not feed._own_title(title[1])


def test_a_retried_or_backfilled_message_is_journaled_once(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    ev = {"type": "message", "channel": "C1", "user": "U1", "ts": "1.2", "text": "x"}
    assert feed.take(*message_update(ev, "UBOT"))  # type: ignore[misc]
    assert not feed.take(*message_update({**ev, "type": "app_mention"}, "UBOT"))  # type: ignore[misc]
    again = _feed(tmp_path)  # a restart reads the journal back
    assert not again.take(*message_update(ev, "UBOT"))  # type: ignore[misc]
    assert again.seq == 1 and again.latest == {"C1": "1.2"}
    rows = anyio.run(again.fetch, 1)
    assert [r["update_id"] for r in rows] == [1]


def test_a_shared_file_reaches_the_event_as_id_name_type_and_size(tmp_path: Path) -> None:
    ev = {
        "type": "message",
        "subtype": "file_share",
        "channel": "C1",
        "user": "U1",
        "ts": "3.0",
        "text": "",
        "files": [
            {
                "id": "F1",
                "name": "a/b.txt",
                "mimetype": "text/plain",
                "size": 5,
                "url_private": "x",
            },
            {"id": "F2", "mode": "tombstone"},
        ],
    }
    _, msg = message_update(ev, "UBOT") or ("", {})
    assert msg["files"] == [{"id": "F1", "name": "a/b.txt", "mimetype": "text/plain", "size": 5}]
    inbox = _inbox(tmp_path)
    data = inbox._event({"update_id": 1, "message": msg})["data"]
    assert json.loads(data["files"]) == msg["files"]
    assert data["text"].endswith("(file) F1 b.txt text/plain 5 bytes")


def test_download_paths_stay_inside_the_bot_work_dir(tmp_path: Path) -> None:
    folder = tmp_path / "bot"
    folder.mkdir()
    (folder / "ok.txt").write_text("ok")
    (tmp_path / "secret").write_text("no")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("no")
    # A junction on Windows: a file symlink there needs a privilege a developer lacks.
    escape = make_escaping_link(folder, outside)
    assert slack_files.inside(folder, "ok.txt") == (folder / "ok.txt").resolve()
    for bad in ("../secret", str(tmp_path / "secret"), escape, "/etc/passwd"):
        with pytest.raises(slack_files.FileError):
            slack_files.inside(folder, bad)
    assert slack_files.safe_name("../../.bashrc") == "bashrc"


def _gate(stdout: bytes, code: int = 0) -> dict[str, object]:
    script = f"import sys; sys.stdin.read(); sys.stdout.buffer.write({stdout!r}); sys.exit({code})"
    return {"argv": [sys.executable, "-c", script], "env": {}}


def test_an_upload_sends_only_the_bytes_the_gate_checked(tmp_path: Path) -> None:
    ok = _gate(b'{"ok": true, "size": 3, "path": "/w/a.txt"}\nabc')
    assert slack_files.gated_read(ok, "momo", tmp_path / "a.txt", 10) == (Path("/w/a.txt"), b"abc")
    refusals = {
        "refused by the file check: content_redacted": _gate(
            b'{"ok": false, "code": "content_redacted", "error": "x"}\n'
        ),
        "could not run": _gate(b"", 1),
        "short read": _gate(b'{"ok": true, "size": 9, "path": "/w/a"}\nabc'),
        "too large": _gate(b'{"ok": true, "size": 3, "path": "/w/a"}\nabc'),
    }
    for why, gate in refusals.items():
        with pytest.raises(slack_files.FileError, match=why):
            slack_files.gated_read(gate, "momo", tmp_path / "a", 2 if why == "too large" else 10)


def test_a_torn_journal_tail_is_cut_before_the_next_append(tmp_path: Path) -> None:
    from kirocrew_channel_slack.socket_feed import _cut_torn_tail

    journal = tmp_path / "socket-journal.jsonl"
    journal.write_bytes(b'{"update_id": 1}\n{"update_id": 2, "key"')
    _cut_torn_tail(journal)
    assert journal.read_bytes() == b'{"update_id": 1}\n'
    _cut_torn_tail(journal)
    assert journal.read_bytes() == b'{"update_id": 1}\n'


@pytest.mark.skipif(os.name != "posix", reason="dir_fd is POSIX only")
def test_downloads_pin_their_folder_on_posix() -> None:
    assert slack_files._DIR_FD


@pytest.mark.skipif(os.name != "posix", reason="O_NOFOLLOW is POSIX only")
def test_state_writes_never_follow_a_planted_link(tmp_path: Path) -> None:
    from kirocrew_channel_slack.socket_feed import open_append_nofollow

    target = tmp_path / "security_policy.json"
    target.write_text("ceiling")
    journal = tmp_path / "j.jsonl"
    journal.symlink_to(target)
    with pytest.raises(OSError):
        open_append_nofollow(journal)
    state = tmp_path / "inbox.json"
    state.symlink_to(target)
    # A link already there when the server starts: the read refuses it.
    with pytest.raises(OSError):
        Inbox("slack", "main", lambda offset: [], {}, state)  # type: ignore[arg-type,return-value]
    # A link planted while it runs: the save replaces the link, never the target.
    state.unlink()
    box = Inbox("slack", "main", lambda offset: [], {}, state)  # type: ignore[arg-type,return-value]
    state.symlink_to(target)
    box._save()
    assert target.read_text() == "ceiling"
    assert not state.is_symlink()


@pytest.mark.skipif(os.name != "posix", reason="O_NOFOLLOW is POSIX only")
def test_a_planted_journal_link_is_never_cut(tmp_path: Path) -> None:
    from kirocrew_channel_slack import owner
    from kirocrew_channel_slack.socket_feed import _cut_torn_tail

    target = tmp_path / "security_policy.json"
    target.write_bytes(b'{"a": 1}\n{"b": 2}')  # no final newline
    journal = tmp_path / "socket-journal.jsonl"
    journal.symlink_to(target)
    with pytest.raises(OSError):
        _cut_torn_tail(journal)
    assert target.read_bytes() == b'{"a": 1}\n{"b": 2}'
    lock_dir = tmp_path / "state"
    lock_dir.mkdir()
    (lock_dir / "server.lock").symlink_to(target)
    with pytest.raises(OSError):
        owner.open_state(lock_dir / "server.lock", os.O_RDWR | os.O_CREAT | os.O_APPEND, "a+b")


@pytest.mark.skipif(os.name != "posix", reason="a file symlink needs a privilege on Windows")
def test_a_download_refuses_a_work_dir_or_received_folder_that_is_a_link(
    tmp_path: Path,
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(slack_files.FileError, match="work dir"):
        slack_files._received_dir(linked_root)
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / slack_files.RECEIVED).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(slack_files.FileError, match="received folder"):
        slack_files._received_dir(plain)
    fresh = tmp_path / "fresh"
    fd = slack_files._received_dir(fresh)
    assert fd is not None
    os.close(fd)
    assert (fresh / slack_files.RECEIVED).is_dir()


def test_a_backfill_cut_short_takes_nothing_so_no_gap_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kirocrew_channel_slack import socket_feed

    monkeypatch.setattr(socket_feed, "BACKFILL_MAX", 2)
    feed = _feed(tmp_path)
    pages = iter(
        [
            {
                "messages": [{"type": "message", "user": "U1", "ts": "5.0", "text": "a"}] * 2,
                "has_more": True,
                "response_metadata": {"next_cursor": "c"},
            }
        ]
    )
    feed._read_pages("history", "C1", "0", lambda cur: next(pages))
    assert feed.latest.get("C1") is None
    whole = iter(
        [
            {
                "messages": [{"type": "message", "user": "U1", "ts": "6.0", "text": "b"}],
                "has_more": False,
            }
        ]
    )
    feed._read_pages("history", "C1", "0", lambda cur: next(whole))
    assert feed.latest.get("C1") == "6.0"


def test_no_posture_gate_refuses_the_account() -> None:
    from kirocrew_channel_slack.posture import PostureGate

    assert PostureGate(None).permits({"allowed_team_ids": "T1"}) is False
    assert PostureGate(None).conversation("C1") is False


def test_a_conversation_the_policy_refuses_is_refused_before_the_tool_runs() -> None:
    from types import SimpleNamespace

    from kirocrew_channel_slack.guard import Guard, Posting

    async def only_c1(conversation: str) -> bool:
        return conversation == "C1"

    keys = Keys({"act": "momo"}, {})
    posting = Posting(None, only_c1)
    posting.allowed.add("momo")
    guard = Guard(
        keys, {"send_message": (AUDIENCE_MODEL, frozenset({"conversation", "text"}))}, posting
    )

    async def call_next(ctx: object) -> str:
        return "sent"

    def ctx(conv: str) -> SimpleNamespace:
        return SimpleNamespace(
            method="tools/call",
            params={"name": "send_message", "arguments": {"conversation": conv, "text": "x"}},
            headers={"authorization": "Bearer act"},
        )

    assert anyio.run(guard, ctx("C1"), call_next) == "sent"
    assert getattr(anyio.run(guard, ctx("C999"), call_next), "is_error", False)


def test_a_backfill_takes_the_oldest_message_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed = _feed(tmp_path)
    order: list[str] = []
    monkeypatch.setattr(feed, "take", lambda key, msg, via="socket": order.append(key) or True)
    newest_first = {
        "messages": [
            {"type": "message", "user": "U1", "ts": ts, "text": "x"} for ts in ("9.0", "8.0", "7.0")
        ],
        "has_more": False,
    }
    feed._read_pages("history", "C1", "0", lambda cur: newest_first)
    # The restart mark is the newest row journaled, so the oldest must go in first.
    assert [k.rsplit(":", 1)[-1] for k in order] == ["7.0", "8.0", "9.0"]


def test_the_server_refuses_a_bot_kiro_crew_has_not_let_post_and_scrubs_its_text() -> None:
    from types import SimpleNamespace

    from kirocrew_channel_slack.guard import Guard, Posting

    keys = Keys({"act": "momo"}, {"ev": "momo"})
    posting = Posting(lambda text: text.replace("SECRET", "[redacted]"))
    guard = Guard(keys, {"send_message": (AUDIENCE_MODEL, frozenset({"text"}))}, posting)
    seen: list[dict] = []

    async def call_next(ctx: object) -> str:
        seen.append(dict(ctx.params["arguments"]))  # type: ignore[attr-defined]
        return "sent"

    def ctx() -> SimpleNamespace:
        return SimpleNamespace(
            method="tools/call",
            params={"name": "send_message", "arguments": {"text": "a SECRET"}},
            headers={"authorization": "Bearer act"},
        )

    refused = anyio.run(guard, ctx(), call_next)
    assert getattr(refused, "is_error", False) and seen == []
    posting.allowed.add("momo")
    assert anyio.run(guard, ctx(), call_next) == "sent"
    assert seen == [{"text": "a [redacted]"}]


def test_kiro_crew_s_own_card_tools_also_pass_the_conversation_gate() -> None:
    from types import SimpleNamespace

    from kirocrew_channel_slack.guard import Guard, Posting

    async def only_c1(conversation: str) -> bool:
        return conversation == "C1"

    keys = Keys({}, {"ev": "momo"})
    guard = Guard(
        keys,
        {"harness_tool": (AUDIENCE_HARNESS, frozenset({"conversation", "title"}))},
        Posting(None, only_c1),
    )

    async def call_next(ctx: object) -> str:
        return "posted"

    def ctx(conv: str) -> SimpleNamespace:
        return SimpleNamespace(
            method="tools/call",
            params={"name": "harness_tool", "arguments": {"conversation": conv, "title": "t"}},
            headers={"authorization": "Bearer ev"},
        )

    assert anyio.run(guard, ctx("C1"), call_next) == "posted"
    assert getattr(anyio.run(guard, ctx("C999"), call_next), "is_error", False)


def test_a_live_arrival_after_the_hello_does_not_move_the_backfill_mark(tmp_path: Path) -> None:
    feed = _feed(tmp_path)

    def row(n: int, ts: str) -> dict:
        return {
            "update_id": n,
            "key": f"message:C1:{ts}",
            "message": {"key": f"message:C1:{ts}", "conversation": "C1", "message_id": ts},
        }

    feed._remember(row(1, "100.0"))  # the last message before the socket dropped
    feed._remember(row(2, "300.0"))  # brought live by the new connection
    marks, _threads = feed._marks_before(200.0)
    assert marks == {"C1": "100.0"}


def test_a_second_server_on_one_state_dir_does_not_start(tmp_path: Path) -> None:
    from kirocrew_channel_slack.owner import hold_state_dir

    first = hold_state_dir(tmp_path / "state")
    try:
        if os.name == "posix":
            # flock is per open file, so a second open in this process is refused too.
            with pytest.raises(SystemExit):
                hold_state_dir(tmp_path / "state")
    finally:
        first.close()
    hold_state_dir(tmp_path / "state").close()


def test_the_stop_query_returns_stop_presses_from_people_the_bot_hears(tmp_path: Path) -> None:
    inbox = _inbox(tmp_path)
    inbox.events = [
        {
            "cursor": "1",
            "name": "message.received",
            "data": {"kind": "message", "user_id": "alice"},
        },
        {"cursor": "2", "name": "message.received", "data": {"kind": "stop", "user_id": "alice"}},
        {"cursor": "3", "name": "message.received", "data": {"kind": "stop", "user_id": "mallory"}},
    ]
    assert [e["cursor"] for e in inbox.stops("momo", 0)] == ["2"]


def test_a_root_with_no_reply_yet_is_a_thread_to_backfill(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    feed._remember(
        {
            "update_id": 1,
            "key": "message:C1:100.0",
            "message": {"key": "message:C1:100.0", "conversation": "C1", "message_id": "100.0"},
        }
    )
    assert ("C1", "100.0") in feed.latest_thread
    _marks, threads = feed._marks_before(200.0)
    assert threads == {("C1", "100.0"): "100.0"}


def test_a_compaction_keeps_the_backfill_marks_of_rows_it_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kirocrew_channel_slack import socket_feed

    feed = _feed(tmp_path)
    feed._remember(
        {
            "update_id": 1,
            "key": "message:C1:100.0",
            "message": {"key": "message:C1:100.0", "conversation": "C1", "message_id": "100.0"},
        }
    )
    monkeypatch.setattr(socket_feed, "KEEP_ROWS", 0)
    feed._compact(offset=2)
    assert feed._rows == []
    assert feed.latest == {"C1": "100.0"}
    assert ("C1", "100.0") in feed.latest_thread
    # A restart reads them back from the marks file; the journal holds no row.
    again = _feed(tmp_path)
    assert again._rows == []
    assert again.latest == {"C1": "100.0"}
    assert ("C1", "100.0") in again.latest_thread


def test_a_live_arrival_does_not_move_a_compacted_conversation_s_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kirocrew_channel_slack import socket_feed

    def row(n: int, ts: str) -> dict[str, Any]:
        key = f"message:C1:{ts}"
        return {
            "update_id": n,
            "key": key,
            "message": {"key": key, "conversation": "C1", "message_id": ts},
        }

    feed = _feed(tmp_path)
    feed._remember(row(1, "100.0"))
    monkeypatch.setattr(socket_feed, "KEEP_ROWS", 0)
    feed._compact(offset=2)
    feed._remember(row(2, "300.0"))  # arrived live after the hello at 205
    marks, _threads = feed._marks_before(200.0)
    assert marks == {"C1": "100.0"}


def test_a_conversation_first_seen_just_before_a_fast_reconnect_is_still_read(
    tmp_path: Path,
) -> None:
    feed = _feed(tmp_path)
    key = "message:C1:100.0"
    feed._remember(
        {
            "update_id": 1,
            "key": key,
            "message": {"key": key, "conversation": "C1", "message_id": "100.0"},
        }
    )
    marks, threads = feed._marks_before(98.0)
    assert marks == {"C1": "98.000000"}
    assert threads == {("C1", "100.0"): "98.000000"}


def test_a_parent_found_by_the_history_sweep_has_its_replies_read(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    key = "message:C1:100.0"
    feed._remember(
        {
            "update_id": 1,
            "key": key,
            "message": {"key": key, "conversation": "C1", "message_id": "100.0"},
        }
    )
    parent = {
        "type": "message",
        "user": "alice",
        "text": "new root",
        "ts": "150.0",
        "thread_ts": "150.0",
        "reply_count": 1,
    }
    reply = {
        "type": "message",
        "user": "alice",
        "text": "reply",
        "ts": "151.0",
        "thread_ts": "150.0",
    }
    asked: list[str] = []

    def replies(channel: str, ts: str, **kw: Any) -> dict[str, Any]:
        asked.append(ts)
        return {"messages": [parent, reply] if ts == "150.0" else []}

    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda **kw: {"messages": [parent]},
        conversations_replies=replies,
    )
    feed.backfill(hello_at=1000.0)
    assert "150.0" in asked
    assert [r["message"]["message_id"] for r in feed._rows] == ["100.0", "150.0", "151.0"]


def test_a_failed_backfill_starts_from_its_gap_next_time(tmp_path: Path) -> None:
    from slack_sdk.errors import SlackApiError

    def fail(cur: Any) -> dict[str, Any]:
        raise SlackApiError("down", {"error": "ratelimited"})

    feed = _feed(tmp_path)
    feed._read_pages("history", "C1", "100.0", fail)
    assert feed.gaps == {("C1", ""): "100.0"}
    key = "message:C1:300.0"
    feed._remember(
        {
            "update_id": 1,
            "key": key,
            "message": {"key": key, "conversation": "C1", "message_id": "300.0"},
        }
    )
    asked: list[str] = []

    def history(channel: str, oldest: str, **kw: Any) -> dict[str, Any]:
        asked.append(oldest)
        return {"messages": []}

    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=history, conversations_replies=lambda **kw: {"messages": []}
    )
    feed.backfill(hello_at=1000.0)
    assert asked == ["100.0"] and feed.gaps == {}
    assert _feed(tmp_path).gaps == {}


def test_a_backfill_saves_its_start_before_the_first_read(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    key = "message:C1:100.0"
    feed._remember(
        {
            "update_id": 1,
            "key": key,
            "message": {"key": key, "conversation": "C1", "message_id": "100.0"},
        }
    )
    saved: list[dict[tuple[str, str], str]] = []

    def history(channel: str, oldest: str, **kw: Any) -> dict[str, Any]:
        saved.append(_feed(tmp_path).gaps)  # what a crash right now would restart from
        return {"messages": []}

    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=history, conversations_replies=lambda **kw: {"messages": []}
    )
    feed.backfill(hello_at=1000.0)
    assert saved[0][("C1", "")] == "100.0"
    assert _feed(tmp_path).gaps == {}


def _roots(feed: SocketFeed, count: int) -> None:
    """*count* journaled top-level messages, the first in D1 and the rest in C1.

    Each is also a thread to backfill, so a pass asks for 2 histories and *count*
    reply lists.
    """
    for n in range(count):
        conv, ts = ("D1" if n == 0 else "C1"), f"{100 + n}.0"
        key = f"message:{conv}:{ts}"
        feed._remember(
            {
                "update_id": n + 1,
                "key": key,
                "message": {"key": key, "conversation": conv, "message_id": ts},
            }
        )


def _join_backfills() -> None:
    # Until none is left: a pass an error ended hands what is left to a new thread.
    while threads := [t for t in threading.enumerate() if t.name == "slack-backfill"]:
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()


def test_a_hello_storm_runs_one_backfill_and_a_429_ends_the_pass(tmp_path: Path) -> None:
    """Ten hellos in a row while Slack rate-limits the reads: 32 reply calls, not 300."""
    from slack_sdk.errors import SlackApiError

    logs: list[str] = []
    feed = _feed(tmp_path, log=lambda event, /, **kw: logs.append(event))
    _roots(feed, 30)
    waits: list[float] = []
    feed._sleep = waits.append
    every_hello_sent = threading.Event()
    count = threading.Lock()
    seen = {"running": 0, "most": 0, "asked": 0}

    def replies(**kw: Any) -> dict[str, Any]:
        with count:
            seen["asked"] += 1
            seen["running"] += 1
            seen["most"] = max(seen["most"], seen["running"])
            limited = seen["asked"] <= 2  # Slack says 429 twice, then answers
        # The first read is answered after the last hello.
        assert every_hello_sent.wait(10)
        with count:
            seen["running"] -= 1
        if limited:
            raise SlackApiError("limited", {"error": "ratelimited"})
        return {"messages": []}

    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda **kw: {"messages": []}, conversations_replies=replies
    )
    for _ in range(10):
        feed._on_raw('{"type": "hello"}')
    every_hello_sent.set()
    _join_backfills()
    # One pass for the first hello and one for the nine that came during it, each
    # ended by its first 429; then the rest of the second: every thread read once.
    assert seen == {"running": 0, "most": 1, "asked": 2 + 30}
    assert logs == ["backfill_pass"] * 3
    # A pass starts only after a rest, never on the heels of the one a 429 ended.
    assert waits == [pytest.approx(300, abs=5)] * 2
    assert feed.gaps == {} and not feed._filling


@pytest.mark.parametrize(("header", "wait"), [("7", 7.0), ("99999", 3600.0), (None, 30.0)])
def test_the_next_backfill_waits_as_long_as_slack_asked(
    tmp_path: Path, header: str | None, wait: float
) -> None:
    from slack_sdk.errors import SlackApiError
    from slack_sdk.web import SlackResponse

    limit = SlackResponse(
        client=None,
        http_verb="POST",
        api_url="",
        req_args={},
        data={"ok": False, "error": "ratelimited"},
        headers={"Retry-After": header} if header else {},
        status_code=429,
    )

    def limited(cur: Any) -> dict[str, Any]:
        raise SlackApiError("limited", limit)

    feed = _feed(tmp_path)
    feed._clock = lambda: 50.0
    assert feed._read_pages("history", "C1", "100.0", limited) is None
    assert feed._pass_due == 50.0 + wait and feed.gaps == {("C1", ""): "100.0"}


@pytest.mark.parametrize("limits", [1, 4])
def test_a_later_page_waits_for_slack_without_losing_the_pages_read(
    tmp_path: Path, limits: int
) -> None:
    from slack_sdk.errors import SlackApiError
    from slack_sdk.web import SlackResponse

    limit = SlackResponse(
        client=None,
        http_verb="POST",
        api_url="",
        req_args={},
        data={"ok": False, "error": "ratelimited"},
        headers={"Retry-After": "7"},
        status_code=429,
    )
    feed = _feed(tmp_path)
    feed.gaps[("C1", "")] = "100.0"
    now, pauses, asked = [0.0], [], []

    def pause(secs: float) -> None:
        pauses.append(secs)
        now[0] += secs

    def read(cursor: str | None) -> dict[str, Any]:
        asked.append(cursor)
        if cursor is None:
            return {
                "messages": [{"type": "message", "ts": "102.0", "text": "newer"}],
                "has_more": True,
                "response_metadata": {"next_cursor": "page-two"},
            }
        if len(asked) <= limits + 1:
            raise SlackApiError("limited", limit)
        return {"messages": [{"type": "message", "ts": "101.0", "text": "older"}]}

    feed._clock, feed._sleep, feed.pace_s = (lambda: now[0]), pause, 1.5
    found = feed._read_pages("history", "C1", "100.0", read)
    assert pauses == [1.5] + [7.0] * min(limits, 3)
    assert asked == [None] + ["page-two"] * (min(limits, 3) + 1)
    assert feed.journal is not None
    rows = (
        [json.loads(line) for line in feed.journal.read_text(encoding="utf-8").splitlines()]
        if feed.journal.exists()
        else []
    )
    if limits == 1:
        assert isinstance(found, list) and found == []
        assert [row["message"]["message_id"] for row in rows] == ["101.0", "102.0"]
        assert feed.gaps == {}
    else:
        assert found is None and feed.gaps == {("C1", ""): "100.0"}
        assert rows == [] and feed._pass_due == now[0] + 7.0


def test_a_backfill_spaces_its_calls(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    _roots(feed, 3)
    now, pauses = [0.0], []

    def pause(secs: float) -> None:
        pauses.append(secs)
        now[0] += secs

    feed._clock, feed._sleep, feed.pace_s = (lambda: now[0]), pause, 1.5
    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda **kw: {"messages": []},
        conversations_replies=lambda **kw: {"messages": []},
    )
    feed.backfill(hello_at=1000.0)
    assert pauses == [1.5] * 4  # five calls: two histories and three reply lists


def test_a_backfill_skips_what_a_read_since_its_hello_already_covers(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    _roots(feed, 3)
    now, asked = [1000.0], []
    feed._clock = lambda: now[0]

    def read(**kw: Any) -> dict[str, Any]:  # each read takes ten seconds
        asked.append(kw.get("ts") or kw["channel"])
        now[0] += 10
        return {"messages": []}

    # The start window is on: it must not bring back a conversation left out as read.
    feed.seed_since_s = 60.0
    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=read,
        conversations_replies=read,
        users_conversations=lambda **kw: {"channels": [{"id": "D1"}, {"id": "C1"}]},
    )
    feed.backfill(hello_at=2000.0, since=990.0)
    assert asked == ["D1", "C1", "102.0", "101.0", "100.0"]  # begun at 1000, 1010, ... 1040
    # The rest of a pass for that same hello: every read began well after it.
    feed.backfill(hello_at=2000.0, since=990.0)
    assert len(asked) == 5
    # A hello that came while the pass ran, at 1015: only the reads begun more
    # than a few seconds after it (1030, 1040) hold everything sent before it.
    feed.backfill(hello_at=2000.0, since=1015.0)
    assert asked[5:] == ["D1", "C1", "102.0"]
    # A hello after every read: something may have been missed anywhere again.
    feed.backfill(hello_at=2000.0, since=now[0])
    assert len(asked) == 8 + 5


def test_hellos_during_a_backfill_ask_for_one_pass_from_the_first_judged_by_the_last(
    tmp_path: Path,
) -> None:
    feed = _feed(tmp_path)
    ticks = iter(range(1000, 2000))
    feed._clock = lambda: float(next(ticks))
    feed._filling = True  # a pass is running
    before = time.time()
    feed._on_raw('{"type": "hello"}')
    between = time.time()
    feed._on_raw('{"type": "hello"}')
    assert feed._again is not None
    hello_at, since = feed._again
    # Marks from before the first hello, so nothing missed before it is passed
    # over; skips judged from the last, so a read made before it is made again.
    assert before <= hello_at <= between and since == 1001.0


def test_an_unfinished_backfill_keeps_its_first_hello_when_a_later_one_waits(
    tmp_path: Path,
) -> None:
    feed = _feed(tmp_path)
    calls: list[tuple[float, float]] = []

    def backfill(hello_at: float, since: float) -> bool:
        calls.append((hello_at, since))
        if len(calls) == 1:
            feed._again = (200.0, 2000.0)
            raise TimeoutError("conversation listing timed out")
        return True

    feed.backfill = backfill  # type: ignore[method-assign]
    feed._again, feed._filling = (100.0, 1000.0), True
    feed._sleep = lambda secs: None
    feed._fill()
    _join_backfills()
    assert calls == [(100.0, 1000.0), (100.0, 2000.0)]
    assert feed._again is None and not feed._filling


def test_the_backfill_reads_with_a_client_that_does_not_retry_a_429(tmp_path: Path) -> None:
    from slack_sdk.http_retry.builtin_handlers import RateLimitErrorRetryHandler

    from kirocrew_channel_slack.server import web_client

    def retries_429(client: WebClient) -> bool:
        return any(isinstance(h, RateLimitErrorRetryHandler) for h in client.retry_handlers)

    base = "http://127.0.0.1:1/"
    assert retries_429(web_client(base, "xoxb-test"))
    reads = web_client(base, "xoxb-test", rate_limit=False)
    assert not retries_429(reads) and len(reads.retry_handlers) == 1  # a dropped connection
    # The feed reads history and replies through the client given for that.
    feed = _feed(tmp_path)
    asked: list[str] = []
    _roots(feed, 1)
    feed.reads = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda **kw: asked.append("history") or {"messages": []},
        conversations_replies=lambda **kw: asked.append("replies") or {"messages": []},
    )
    feed.backfill(hello_at=1000.0)
    assert asked == ["history", "replies"]


def test_a_reconnect_right_after_a_backfill_rests_before_it_reads_again(tmp_path: Path) -> None:
    from kirocrew_channel_slack import socket_feed

    feed = _feed(tmp_path)
    _roots(feed, 3)
    now, pauses, asked = [1000.0], [], []

    def pause(secs: float) -> None:
        pauses.append(secs)
        now[0] += secs

    feed._clock, feed._sleep = (lambda: now[0]), pause
    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda **kw: asked.append(kw) or {"messages": []},
        conversations_replies=lambda **kw: asked.append(kw) or {"messages": []},
    )
    feed._on_raw('{"type": "hello"}')
    _join_backfills()
    assert len(asked) == 5 and pauses == []
    # The socket broke and came back at once: no second burst of reads on its heels.
    feed._on_raw('{"type": "hello"}')
    _join_backfills()
    assert pauses == [300.0] and len(asked) == 10
    assert socket_feed.BACKFILL_REST_S == 300


def test_a_waiting_backfill_saves_its_starts_across_a_restart(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    _roots(feed, 2)
    now, pauses, asked, saved = [1000.0], [], [], []
    feed._clock = lambda: now[0]
    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda **kw: {"messages": []},
        conversations_replies=lambda **kw: {"messages": []},
    )
    feed._on_raw('{"type": "hello"}')
    _join_backfills()
    assert feed.gaps == {}

    def pause(secs: float) -> None:
        pauses.append(secs)
        now[0] += secs
        key, message = message_update(
            {"type": "message", "channel": "C1", "ts": "2000.0", "text": "live"}, "UBOT"
        ) or ("", {})
        feed.take(key, message)
        restarted = _feed(tmp_path)
        saved.append(dict(restarted.gaps))
        restarted.web = SimpleNamespace(  # type: ignore[assignment]
            conversations_history=lambda **kw: asked.append(kw) or {"messages": []},
            conversations_replies=lambda **kw: {"messages": []},
        )
        restarted.backfill(hello_at=3000.0)

    feed._sleep = pause
    feed._on_raw('{"type": "hello"}')
    _join_backfills()
    assert pauses == [300.0]
    assert saved[0][("C1", "")] == "101.0"
    assert [call["oldest"] for call in asked if call["channel"] == "C1"] == ["101.0"]


def test_a_gap_that_keeps_failing_is_dropped_and_a_gone_thread_at_once(tmp_path: Path) -> None:
    from slack_sdk.errors import SlackApiError

    from kirocrew_channel_slack import socket_feed

    def fail(error: str) -> Callable[[Any], dict[str, Any]]:
        def call(cur: Any) -> dict[str, Any]:
            raise SlackApiError("no", {"error": error})

        return call

    logs: list[str] = []
    feed = _feed(tmp_path, log=lambda event, /, **kw: logs.append(event))
    for _ in range(socket_feed.GAP_TRIES - 1):
        assert feed._read_pages("history", "C1", "100.0", fail("internal_error")) == []
        assert feed.gaps == {("C1", ""): "100.0"} and logs == []
    # A read that works in between starts the count again.
    feed._read_pages("history", "C1", "100.0", lambda cur: {"messages": []})
    for _ in range(socket_feed.GAP_TRIES - 1):
        feed._read_pages("history", "C1", "100.0", fail("internal_error"))
    assert feed.gaps == {("C1", ""): "100.0"}
    feed._read_pages("history", "C1", "100.0", fail("internal_error"))
    assert feed.gaps == {} and logs == ["backfill_dropped"]

    # A read that never loads counts the same, and ends the pass each time.
    def slow(cur: Any) -> dict[str, Any]:
        raise TimeoutError("timed out")

    for _ in range(socket_feed.GAP_TRIES - 1):
        with pytest.raises(TimeoutError):
            feed._read_pages("history", "C9", "5.0", slow)
    # Given up at the fifth: the pass goes on to the gaps after it.
    assert feed._read_pages("history", "C9", "5.0", slow) == []
    assert feed.gaps == {} and logs == ["backfill_dropped"] * 2
    # A deleted thread's gap is dropped at once; its tracking marks are kept.
    _roots(feed, 2)
    feed.kept_threads[("C1", "101.0")] = "101.0"
    feed._read_pages("replies", "C1", "101.0", fail("thread_not_found"), "101.0")
    assert feed.latest_thread[("C1", "101.0")] == "101.0"
    assert feed.kept_threads[("C1", "101.0")] == "101.0"
    assert logs == ["backfill_dropped"] * 3 and _feed(tmp_path).gaps == {}
    asked: list[str] = []
    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda channel, **kw: asked.append(channel) or {"messages": []},
        conversations_replies=lambda ts, **kw: asked.append(ts) or {"messages": []},
    )
    # The same catch-up leaves out both the given-up conversation and thread.
    assert feed.backfill(hello_at=1000.0)
    assert asked == ["D1", "100.0"]
    assert feed.latest["C1"] == "101.0"
    assert feed.latest_thread[("C1", "101.0")] == "101.0"
    feed._again = (1000.0, feed._clock())
    feed._fill()
    assert feed._again is None and not feed._filling
    asked.clear()
    # A conversation whose saved start was given up is still read on the next
    # connect, from the newest message held: nothing sent later is passed over.
    feed.backfill(hello_at=1000.0)
    assert asked == ["D1", "C1", "101.0", "100.0"]


def test_an_error_that_is_not_slack_s_ends_the_pass_and_its_rest_is_read_later(
    tmp_path: Path,
) -> None:
    logs: list[str] = []
    feed = _feed(tmp_path, log=lambda event, /, **kw: logs.append(event))
    _roots(feed, 2)
    asked, kept = [], []

    def history(channel: str, **kw: Any) -> dict[str, Any]:
        asked.append(channel)
        if len(asked) == 2:  # the second read times out, once
            kept.append(dict(feed.gaps))
            raise TimeoutError("timed out")
        return {"messages": []}

    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=history, conversations_replies=lambda **kw: {"messages": []}
    )
    waits: list[float] = []
    feed._sleep = waits.append
    ticks = iter(range(1000, 100_000, 10))
    feed._clock = lambda: float(next(ticks))  # each look at the clock is ten seconds later
    feed._on_raw('{"type": "hello"}')
    _join_backfills()
    # The pass ended at the timeout with its unread starts saved. After a rest (300 s
    # less one look at the clock) its rest was read: C1 again, and not D1, which the
    # first pass had read whole.
    assert logs == ["backfill_pass", "backfill_crashed", "backfill_pass"]
    assert kept == [{("C1", ""): "101.0", ("D1", "100.0"): "100.0", ("C1", "101.0"): "101.0"}]
    assert asked == ["D1", "C1", "C1"] and waits == [290.0]
    assert feed.gaps == {} and not feed._filling


class _FakeClient:
    """A Socket Mode client that is up or down as the test says."""

    def __init__(self, up: list[bool], fail: Exception | None = None) -> None:
        self.up, self.fail, self.closed = up, fail, False

    def connect(self) -> None:
        if self.fail:
            raise self.fail

    def is_connected(self) -> bool:
        return self.up[0]

    def close(self) -> None:
        self.closed = True


def _down_link(
    tmp_path: Path, fail: Exception | None = None
) -> tuple[SocketFeed, list[float], list[float], list[_FakeClient], list[Any], list[bool]]:
    """A feed whose every new client is down, on a clock the test moves. Returns it
    with the clock, the waits before each reconnect, the clients made, the log and
    the switch that brings the clients up."""
    logs: list[Any] = []
    feed = _feed(tmp_path, log=lambda event, /, **kw: logs.append((event, kw)))
    now, waits, made, up = [1000.0], [], [], [False]

    def pause(secs: float) -> None:
        waits.append(secs)
        now[0] += secs

    def make() -> _FakeClient:
        made.append(_FakeClient(up, fail))
        return made[-1]

    feed._clock, feed._sleep, feed._new_client = (lambda: now[0]), pause, make  # type: ignore
    feed.client = make()  # type: ignore[assignment]
    feed._opened_at = now[0]  # as start() notes it
    return feed, now, waits, made, logs, up


def test_a_link_that_keeps_breaking_is_reopened_ever_more_slowly_and_never_given_up(
    tmp_path: Path,
) -> None:
    feed, now, waits, made, logs, up = _down_link(tmp_path)
    for _ in range(300):
        now[0] += 1  # the watch finds the socket down a second later
        feed._reconnect()
    # Each wait is twice the last, up to the cap: from then on 12 tries an hour.
    assert waits[:7] == [5, 10, 20, 40, 80, 160, 300] and set(waits[6:]) == {300}
    # Never given up: a new client, and one log line, for every try.
    assert len(made) == 1 + 300 and all(old.closed for old in made[1:])
    assert {event for event, _ in logs} == {"socket_reconnect"}
    assert [line["wait_s"] for _, line in logs] == waits
    # The first found the session closed; each later one follows a connect that failed.
    assert [line["cause"] for _, line in logs[:3]] == ["session_dead"] + ["connect_failed"] * 2
    # A try that comes up and stays up a minute ends the row: its break is
    # reopened at once, and the wait after the next short one starts from the beginning.
    up[0] = True
    feed._reconnect()
    assert feed.client is made[-1] and made[0].closed and not made[-1].closed
    up[0] = False
    now[0] += 60
    feed._reconnect()
    assert len(waits) == 301 and logs[-1][1]["wait_s"] == 0.0 and logs[-1][1]["lived_s"] == 60.0
    now[0] += 1
    feed._reconnect()
    assert waits[-1] == 5


def test_a_connect_that_fails_waits_longer_and_keeps_the_client_in_place(tmp_path: Path) -> None:
    feed, now, waits, made, logs, _up = _down_link(tmp_path, OSError("network is unreachable"))
    for _ in range(3):
        now[0] += 1
        feed._reconnect()
    assert waits == [5, 10, 20] and feed.client is made[0] and not made[0].closed
    assert all(new.closed for new in made[1:])
    assert logs.count(("socket_connect_failed", {"error": "OSError"})) == 3


def test_a_slow_first_connect_does_not_count_as_session_life(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed, now, waits, _made, logs, _up = _down_link(tmp_path)
    connect = _FakeClient.connect

    def slow_connect(client: _FakeClient) -> None:
        now[0] += 59.0
        connect(client)

    monkeypatch.setattr(_FakeClient, "connect", slow_connect)
    monkeypatch.setattr(feed, "_watch", lambda: None)
    feed.start()
    for thread in threading.enumerate():
        if thread.name == "slack-reconnect":
            thread.join(10)
            assert not thread.is_alive()
    assert feed._opened_at == now[0]
    now[0] += 2.0
    feed._reconnect()
    assert waits == [5.0]
    assert logs[0][1]["lived_s"] == 2.0


@pytest.mark.parametrize("failed", [False, True])
def test_a_slow_connect_does_not_count_as_a_session_that_lasted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    feed, now, waits, _made, _logs, up = _down_link(
        tmp_path, OSError("network is unreachable") if failed else None
    )
    up[0] = not failed
    connect = _FakeClient.connect

    def slow_connect(client: _FakeClient) -> None:
        now[0] += 59.0
        connect(client)

    monkeypatch.setattr(_FakeClient, "connect", slow_connect)
    feed._reconnect()
    assert feed._opened_at == now[0]
    now[0] += 2.0
    feed._reconnect()
    assert waits == [5.0, 10.0]
    assert feed._opened_at == now[0]


def test_the_reconnect_line_says_why_the_session_ended(tmp_path: Path) -> None:
    feed, now, _waits, _made, logs, up = _down_link(tmp_path)
    up[0] = True  # each new client comes up

    def line() -> dict[str, Any]:
        feed._reconnect()
        assert logs[-1][0] == "socket_reconnect"
        return {name: logs[-1][1][name] for name in ("cause", "reason", "lived_s")}

    # Slack's own message, with the one word it gives as its reason.
    now[0] += 7200
    feed._on_raw('{"type": "disconnect", "reason": "refresh_requested", "debug_info": {"x": 1}}')
    assert feed._asked
    assert line() == {"cause": "slack_disconnect", "reason": "refresh_requested", "lived_s": 7200.0}
    # A reason that is not one plain word is left out.
    feed._on_raw(json.dumps({"type": "disconnect", "reason": "see https://example.test/?t=1"}))
    assert line()["reason"] == ""
    # An error on the socket: its type and errno, never its message.
    now[0] += 90
    feed._on_socket_error(BrokenPipeError(32, "what the socket said"))
    assert line() == {"cause": "socket_error", "reason": "BrokenPipeError 32", "lived_s": 90.0}
    # Neither: the watch found the session closed.
    now[0] += 3
    assert line() == {"cause": "session_dead", "reason": "", "lived_s": 3.0}
    assert "what the socket said" not in json.dumps([kw for _, kw in logs], default=str)


def test_slack_s_disconnect_message_brings_a_new_client_before_the_old_is_closed(
    tmp_path: Path,
) -> None:
    feed = _feed(tmp_path)
    old, new = feed.client, _FakeClient([True])
    made, closed = threading.Event(), threading.Event()
    seen: list[bool] = []
    close = old.close

    def close_old() -> None:
        seen.append(feed.client is new)  # the new client is in place first
        close()
        closed.set()

    old.connect = lambda: None  # type: ignore[method-assign]
    old.is_connected = lambda: True  # type: ignore[method-assign]
    old.close = close_old  # type: ignore[method-assign]
    feed._new_client = lambda: made.set() or new  # type: ignore
    feed._sleep = lambda secs: None  # no wait before the reconnect
    feed.start()
    try:
        # As Slack sends it before it ends a connection, through the SDK's own path
        # for a received message: the feed opens the new client, and the SDK's own
        # reconnect for this message does nothing.
        old._on_message('{"type": "disconnect", "reason": "refresh_requested"}')
        assert made.wait(10) and closed.wait(10)
        assert seen == [True] and feed.client is new
    finally:
        feed.stop()
    assert new.closed


def test_a_socket_error_is_logged_with_its_frames_now_and_then(tmp_path: Path) -> None:
    from kirocrew_channel_slack import socket_feed

    logs: list[Any] = []
    feed = _feed(tmp_path, log=lambda event, /, **kw: logs.append((event, kw)))
    now = [1000.0]
    feed._clock = lambda: now[0]
    message = " ".join(["what", "the", "socket", "said"])
    try:
        raise BrokenPipeError(32, message)
    except BrokenPipeError as exc:
        error = exc
    for _ in range(100):
        feed.client._on_error(error)  # the SDK's own path to the listener
    assert len(logs) == 1 and logs[0][0] == "socket_error"
    assert logs[0][1]["error"] == "BrokenPipeError" and logs[0][1]["errno"] == 32
    assert "test_channel_slack_server.py" in "".join(logs[0][1]["trace"])
    assert message not in json.dumps(logs[0][1])  # frames only, never the message
    now[0] += socket_feed.ERROR_TRACE_EVERY_S
    feed.client._on_error(error)
    assert len(logs) == 2 and logs[1][1]["count"] == 101


def _ws_frame(opcode: int, payload: bytes = b"") -> bytes:
    return bytes([0x80 | opcode, len(payload)]) + payload  # payloads here are short


def _ws_read(conn: Any) -> int:
    """Read one frame a client sent (masked) and return its opcode."""

    def exact(count: int) -> bytes:
        data = b""
        while len(data) < count:
            chunk = conn.recv(count - len(data))
            if not chunk:
                raise ConnectionError("closed")
            data += chunk
        return data

    first, second = exact(2)
    size = second & 0x7F
    if size == 126:
        size = int.from_bytes(exact(2), "big")
    exact(4 + size)  # the mask and the payload
    return first & 0x0F


def test_a_session_after_a_real_break_stays_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fake Slack over loopback TLS ends session 1 after one ping and holds
    session 2. On CPython 3.12 the SDK's receive thread keeps the first break as a
    stale ``ssl`` error and reads "no data yet" on session 2 as that error, so a
    client reused for session 2 closes it at once, and every session after it."""
    import socket
    import ssl
    import subprocess

    from slack_sdk.socket_mode import SocketModeClient
    from slack_sdk.socket_mode.builtin import connection as sdk_connection

    from kiro_crew.platform_compat import trusted_system_bin

    openssl = trusted_system_bin("openssl")
    if openssl is None:
        pytest.skip("openssl not available in a trusted system directory")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=127.0.0.1"]
        + ["-days", "1", "-keyout", str(key), "-out", str(cert)],
        check=True,
        capture_output=True,
        cwd=str(tmp_path),
    )
    served = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    served.load_cert_chain(str(cert), str(key))
    trusted = ssl.create_default_context(cafile=str(cert))
    trusted.check_hostname = False  # the certificate names no address
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    sessions: list[int] = []
    held = threading.Event()

    def session(conn: Any, number: int) -> None:
        try:
            request = b""
            while b"\r\n\r\n" not in request:
                request += conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                b"Connection: Upgrade\r\nSec-WebSocket-Accept: test-accept\r\n\r\n"
            )
            conn.sendall(_ws_frame(0x1, b'{"type": "hello"}'))
            conn.settimeout(0.3)
            pongs = 0
            while True:
                try:
                    opcode = _ws_read(conn)
                except TimeoutError:
                    if number == 1:
                        # As Slack ends an old connection: one ping, then gone.
                        conn.sendall(_ws_frame(0x9, b"ping"))
                        conn.close()
                        return
                    conn.sendall(_ws_frame(0x9, b"ping"))
                    continue
                if opcode == 0x9:
                    conn.sendall(_ws_frame(0xA))
                elif opcode == 0xA:
                    pongs += 1
                    if pongs == 10:  # ten pings answered, 0.3 s apart: three seconds up
                        held.set()
        except OSError:
            pass  # the client closed it

    def accept_loop() -> None:
        while True:
            try:
                conn, _ = listener.accept()
                sessions.append(len(sessions) + 1)
                tls = served.wrap_socket(conn, server_side=True)
            except OSError:
                return
            threading.Thread(target=session, args=(tls, sessions[-1]), daemon=True).start()

    def tls_socket(
        server_hostname: str, server_port: int, receive_timeout: float, ssl_context: Any, **kw: Any
    ) -> Any:
        # The SDK's own TLS branch, which it takes on port 443 only.
        sock = socket.create_connection((server_hostname, server_port), receive_timeout)
        return ssl_context.wrap_socket(sock, server_hostname=server_hostname)

    monkeypatch.setattr(sdk_connection, "_establish_new_socket_connection", tls_socket)
    # WebSocket accept validation is not what this reconnect test exercises.
    monkeypatch.setattr(sdk_connection, "_validate_sec_websocket_accept", lambda key, headers: True)
    port = listener.getsockname()[1]
    monkeypatch.setattr(
        SocketModeClient, "issue_new_wss_url", lambda self: f"wss://127.0.0.1:{port}/link"
    )
    threading.Thread(target=accept_loop, daemon=True).start()
    feed = SocketFeed(
        "xapp-test", WebClient(token="xoxb-test", ssl=trusted), "UBOT", tmp_path / "j.jsonl", 0
    )
    feed._sleep = lambda secs: None  # type: ignore[assignment]  # no wait before the reconnect
    feed.start()
    try:
        # A minute: a break the SDK meets as a plain end of data, and not as an
        # error, is noticed only by its fifth failed ping, 25 seconds on.
        assert held.wait(60), f"no session was held: {len(sessions)} opened"
        assert feed.client.is_connected() and sessions == [1, 2]
    finally:
        feed.stop()
        listener.close()


def test_a_restored_pending_message_is_passed_to_on_event(tmp_path: Path) -> None:
    event = {"data": {"message_id": "m1", "conversation_id": "C1"}}
    (tmp_path / "inbox.json").write_text(
        json.dumps({"acked": {}, "pending": [event], "fetched": 1}), encoding="utf-8"
    )
    seen: list[dict[str, Any]] = []

    async def fetch(offset: int) -> list[dict[str, Any]]:
        return []

    Inbox("slack", "main", fetch, {}, tmp_path / "inbox.json", on_event=seen.append)
    assert seen == [event]


def test_reply_grants_open_only_for_the_bot_that_hears_the_sender() -> None:
    from kirocrew_channel_slack.server import ReplyGrants

    grants = ReplyGrants({"a": ["*"], "b": ["alice"]})

    def msg(user: str, conv: str, is_bot: bool = False) -> dict[str, Any]:
        return {
            "kind": "message",
            "user_id": user,
            "conversation_id": conv,
            "thread_id": "",
            "message_id": "1.0",
            "sender_is_bot": "true" if is_bot else "false",
            "files": "[]",
        }

    grants.note(msg("BCI", "C1", is_bot=True))  # an integration's post opens nothing
    assert not grants.allows("a", "send", "C1", "")
    grants.note(msg("alice", "C2"))
    assert grants.allows("a", "send", "C2", "") and grants.allows("b", "send", "C2", "")
    grants.note(msg("carol", "C3"))  # b does not hear carol
    assert grants.allows("a", "send", "C3", "") and not grants.allows("b", "send", "C3", "")


def test_an_envelope_from_another_workspace_is_acked_and_dropped(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    feed.team_id = "TA"
    acks: list[str] = []
    client = SimpleNamespace(send_socket_mode_response=lambda r: acks.append(r.envelope_id))
    event = {"type": "message", "channel": "D1", "user": "alice", "text": "hi", "ts": "5.0"}
    for env_id, team in (("e1", "TB"), ("e2", "TA")):
        req = SimpleNamespace(
            type="events_api",
            envelope_id=env_id,
            retry_attempt=0,
            payload={"team_id": team, "event": event},
        )
        feed._on_request(client, req)  # type: ignore[arg-type]
    assert acks == ["e1", "e2"]
    assert len(feed._rows) == 1


def test_a_thread_found_in_history_survives_a_crash_before_its_replies(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    key = "message:C1:100.0"
    feed._remember(
        {
            "update_id": 1,
            "key": key,
            "message": {"key": key, "conversation": "C1", "message_id": "100.0"},
        }
    )
    parent = {
        "type": "message",
        "user": "alice",
        "text": "root",
        "ts": "150.0",
        "thread_ts": "150.0",
        "reply_count": 1,
    }

    def crash(**kw: Any) -> dict[str, Any]:
        raise RuntimeError("killed before the reply sweep")

    feed.web = SimpleNamespace(  # type: ignore[assignment]
        conversations_history=lambda **kw: {"messages": [parent]},
        conversations_replies=crash,
    )
    with pytest.raises(RuntimeError):
        feed.backfill(hello_at=1000.0)
    restarted = _feed(tmp_path)
    assert restarted.gaps.get(("C1", "150.0")) == "150.0"
    assert ("C1", "") not in restarted.gaps


def test_a_mention_only_subscription_backfills_only_mentions_and_dms(tmp_path: Path) -> None:
    feed = _feed(tmp_path, channel_messages=False)
    plain = {"type": "message", "user": "alice", "text": "for the other bot", "ts": "100.0"}
    mention = {**plain, "text": "hi <@UBOT>", "ts": "101.0"}
    feed._read_pages("history", "C1", "1.0", lambda cur: {"messages": [plain, mention]})
    feed._read_pages("history", "D1", "1.0", lambda cur: {"messages": [plain]})
    assert [(r["message"]["conversation"], r["message"]["message_id"]) for r in feed._rows] == [
        ("C1", "101.0"),
        ("D1", "100.0"),
    ]


def test_only_the_kind_a_live_message_came_from_counts_as_fully_subscribed(
    tmp_path: Path,
) -> None:
    feed = _feed(tmp_path, channel_messages=False)
    feed._note_channel_type("G1", "mpim")  # a group DM message
    feed.conv_types["C1"] = "channel"
    plain = {"type": "message", "user": "alice", "text": "for the other bot", "ts": "100.0"}
    feed._read_pages("history", "C1", "1.0", lambda cur: {"messages": [plain]})
    assert feed._rows == []
    reloaded = SocketFeed(
        "xapp-test", WebClient(token="xoxb-test"), "UBOT", tmp_path / "j.jsonl", 0
    )
    # C1's kind is saved too (a backfill saves its marks); only mpim is fully subscribed.
    assert reloaded.full_types == {"mpim"} and reloaded.conv_types["G1"] == "mpim"


def test_a_seeded_channel_is_judged_by_its_own_kind(tmp_path: Path) -> None:
    feed = _feed(tmp_path, channel_messages=False)
    feed.full_types = {"channel"}
    feed.seed_since_s = 60
    plain = {"type": "message", "user": "alice", "text": "hello", "ts": "9999999999.0"}
    feed.web = SimpleNamespace(  # type: ignore[assignment]
        users_conversations=lambda **kw: {
            "channels": [{"id": "C7", "is_channel": True}],
            "response_metadata": {},
        },
        conversations_history=lambda **kw: {"messages": [plain]},
        conversations_replies=lambda **kw: {"messages": []},
    )
    feed.backfill(hello_at=1000.0)
    assert feed.conv_types["C7"] == "channel"
    assert [r["message"]["conversation"] for r in feed._rows] == ["C7"]


def test_a_reaction_from_a_bot_is_marked_as_a_bot(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    feed.web = SimpleNamespace(  # type: ignore[assignment]
        users_info=lambda user: {"user": {"is_bot": user == "BOTU"}}
    )
    client = SimpleNamespace(send_socket_mode_response=lambda r: None)
    for n, user in enumerate(("BOTU", "alice")):
        req = SimpleNamespace(
            type="events_api",
            envelope_id=f"e{n}",
            retry_attempt=0,
            payload={
                "event": {
                    "type": "reaction_added",
                    "user": user,
                    "reaction": "x",
                    "event_ts": f"{n}.0",
                    "item": {"type": "message", "channel": "C1", "ts": "1.0"},
                }
            },
        )
        feed._on_request(client, req)  # type: ignore[arg-type]
    assert [(r["message"]["user"], r["message"]["is_bot"]) for r in feed._rows] == [
        ("BOTU", True),
        ("alice", False),
    ]


def test_a_thread_backfill_skips_the_parent_its_mark_already_covers(tmp_path: Path) -> None:
    feed = _feed(tmp_path)
    parent = {"type": "message", "user": "alice", "text": "root", "ts": "100.0"}
    reply = {**parent, "text": "reply", "ts": "105.0", "thread_ts": "100.0"}
    feed._read_pages("replies", "C1", "101.0", lambda cur: {"messages": [parent, reply]})
    assert [r["message"]["message_id"] for r in feed._rows] == ["105.0"]


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows parent watch")
def test_a_windows_server_whose_parent_is_gone_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    from kirocrew_channel_slack import owner

    exits: list[int] = []
    monkeypatch.setattr(owner.os, "_exit", lambda code: exits.append(code))
    owner._exit_with_windows_parent(0xFFFFFFF0)  # no such process: no handle opens
    assert exits == [0]


@pytest.mark.skipif(os.name != "posix", reason="the parent watch is POSIX only")
def test_a_server_whose_host_is_already_gone_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    from kirocrew_channel_slack import owner

    exits: list[int] = []
    monkeypatch.setattr(owner.os, "_exit", lambda code: exits.append(code))
    monkeypatch.setattr(
        owner.threading, "Thread", lambda **kw: type("T", (), {"start": lambda s: None})()
    )
    owner.exit_with_parent(os.getppid() + 1)
    assert exits == [0]
