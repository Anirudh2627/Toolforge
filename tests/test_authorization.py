"""Tests for pre-execution mutation authorization and grounding evidence."""

from __future__ import annotations

import json
from dataclasses import fields

import pytest

from conftest import make_calendar_task
from toolforge.authorization import (
    ERR_AMBIGUOUS_TARGET,
    ERR_UNAUTHORIZED_OPERATION,
    ERR_UNGROUNDED_MUTATION,
    OPERATION_CATEGORIES,
    TOOL_METADATA,
    TOOL_OPERATION_RULES,
    EvidenceLedger,
    MutationAuthorizationGate,
    RequestIntent,
    tool_metadata,
)
from toolforge.config import EnvSettings
from toolforge.executor import Executor, PolicyContext, ScriptedPolicy
from toolforge.inference import tools_fingerprint
from toolforge.schemas import ToolSpec
from toolforge.tasks import ExpectedOutcome, Task

FINAL = {"action": "final_answer", "content": "Done."}

EXPECTED_WRITE_TOOLS = {
    "calendar.create_event", "calendar.update_event", "calendar.cancel_event",
    "email.move_message", "email.draft_reply", "email.send_email", "email.send_draft",
    "files.create_file", "files.update_file", "files.delete_file",
    "crm.create_contact", "crm.update_contact", "crm.add_note", "crm.log_interaction",
    "todo.create_task", "todo.assign_task", "todo.update_task_status",
    "todo.set_task_deadline", "todo.cancel_task",
}

EXPECTED_GROUNDING = {
    "calendar.create_event": (("attendees", "recipient"),),
    "calendar.update_event": (("event_id", "identifier"), ("attendees", "recipient")),
    "calendar.cancel_event": (("event_id", "identifier"),),
    "email.move_message": (("message_id", "identifier"), ("folder", "folder")),
    "email.draft_reply": (("message_id", "identifier"),),
    "email.send_email": (("to", "recipient"),),
    "email.send_draft": (("draft_id", "identifier"),),
    "files.create_file": (("path", "path"),),
    "files.update_file": (("path", "path"),),
    "files.delete_file": (("path", "path"),),
    "crm.create_contact": (("email", "recipient"), ("company_id", "identifier")),
    "crm.update_contact": (("contact_id", "identifier"), ("email", "recipient")),
    "crm.add_note": (("contact_id", "identifier"),),
    "crm.log_interaction": (("contact_id", "identifier"),),
    "todo.create_task": (),
    "todo.assign_task": (("task_id", "identifier"), ("assignee", "recipient")),
    "todo.update_task_status": (("task_id", "identifier"),),
    "todo.set_task_deadline": (("task_id", "identifier"),),
    "todo.cancel_task": (("task_id", "identifier"),),
}

EXPECTED_FAMILY_FINGERPRINTS = {
    "calendar": "e2f460aca9ea5e90",
    "email": "18793df321902932",
    "files": "c39fdc11af992681",
    "crm": "abe479d7da1f6ee6",
    "sql": "6525df2c7c8a46f2",
    "todo": "66cc58d1321f20e9",
}


def call(tool: str, arguments: dict) -> dict:
    return {"action": "tool_call", "tool": tool, "arguments": arguments}


def email_fixture(messages: list[dict] | None = None) -> dict:
    messages = messages or []
    return {
        "current_date": "2026-03-02",
        "user_email": "user@example.com",
        "folders": ["inbox", "archive", "spam", "sent", "drafts"],
        "messages": messages,
        "next_message_num": len(messages) + 1,
    }


def message(msg_id: str = "msg_001", frm: str = "alice@example.com",
            subject: str = "Q1 budget", body: str = "Budget details.") -> dict:
    return {
        "id": msg_id, "from": frm, "to": "user@example.com",
        "subject": subject, "body": body, "date": "2026-03-01T10:00",
        "folder": "inbox", "read": False, "in_reply_to": None,
    }


def files_fixture() -> dict:
    return {
        "current_date": "2026-03-02",
        "files": [{
            "path": "/notes/todo.md", "content": "# Todo\n",
            "modified": "2026-03-01T10:00", "tags": ["personal"],
        }],
    }


def two_event_fixture() -> dict:
    return {
        "current_date": "2026-03-02",
        "user_email": "user@example.com",
        "next_event_num": 3,
        "events": [
            {"id": "evt_001", "title": "Review", "date": "2026-03-03",
             "start": "09:00", "end": "09:30", "attendees": ["alice@example.com"],
             "location": "Zoom", "notes": "", "status": "scheduled"},
            {"id": "evt_002", "title": "Review", "date": "2026-03-04",
             "start": "11:00", "end": "12:00", "attendees": ["bob@example.com"],
             "location": "Room A", "notes": "", "status": "scheduled"},
        ],
    }


def make_task(task_id: str, family: str, request: str, fixture: dict, *,
              max_steps: int = 8, expected: ExpectedOutcome | None = None) -> Task:
    return Task(
        task_id=task_id, family=family, request=request,
        category="single_step_selection", difficulty="easy",
        fixture=fixture, fixture_seed=0,
        expected=expected or ExpectedOutcome(
            terminal_action="final_answer", checks=[],
            forbid_state_changes=False, max_invalid_calls=None),
        tool_families=[family], max_steps=max_steps, tags=["unit-test"],
        source="handwritten", benchmark_seed=0, benchmark_version="test",
    )


def install_execute_spy(monkeypatch, executor: Executor, task: Task,
                        family: str) -> tuple[dict, list]:
    router = executor.build_router(task)
    env = router.environments[family]
    original = env.execute
    invocations: list[tuple[str, dict]] = []

    def counted(tool_name: str, arguments: dict):
        invocations.append((tool_name, dict(arguments)))
        return original(tool_name, arguments)

    monkeypatch.setattr(env, "execute", counted)
    monkeypatch.setattr(executor, "build_router", lambda _: router)
    return router, invocations


# ---------------------------------------------------------------------------
# Metadata and compatibility
# ---------------------------------------------------------------------------

def test_every_tool_is_classified_read_or_write(registry):
    specs = {spec.name: spec for spec in registry.tool_specs()}
    assert set(TOOL_METADATA) == set(specs)
    assert {name for name, meta in TOOL_METADATA.items() if meta.access == "write"} == \
        EXPECTED_WRITE_TOOLS
    assert set(TOOL_OPERATION_RULES) == EXPECTED_WRITE_TOOLS
    for name, meta in TOOL_METADATA.items():
        assert meta.access in {"read", "write"}, name
        if meta.access == "read":
            assert meta.grounding_args == (), name
            assert meta.operation is None, name
        else:
            assert meta.operation in OPERATION_CATEGORIES, name
            assert TOOL_OPERATION_RULES[name].category == meta.operation, name
    for name in ("sql.list_tables", "sql.describe_table", "sql.run_query"):
        assert tool_metadata(name).access == "read"


def test_every_write_tool_defines_appropriate_grounding_args(registry):
    specs = {spec.name: spec for spec in registry.tool_specs()}
    for name, expected in EXPECTED_GROUNDING.items():
        meta = tool_metadata(name)
        assert meta.access == "write"
        actual = tuple((arg.name, arg.kind) for arg in meta.grounding_args)
        assert actual == expected, name
        properties = specs[name].parameters.get("properties", {})
        for arg in meta.grounding_args:
            assert arg.name in properties, (name, arg.name)
    # Free-text fields are intentionally not grounding-critical.
    assert "body" not in {a.name for a in tool_metadata("email.send_email").grounding_args}
    assert "subject" not in {a.name for a in tool_metadata("email.send_email").grounding_args}
    assert "content" not in {a.name for a in tool_metadata("files.create_file").grounding_args}


def test_model_visible_tool_schemas_and_grammar_fingerprints_unchanged(registry):
    all_specs = registry.tool_specs()
    for spec in all_specs:
        serialized = spec.to_dict()
        assert set(serialized) == {"name", "description", "parameters"}
        assert "access" not in json.dumps(serialized)
        assert "grounding" not in json.dumps(serialized)
        assert ToolSpec.from_dict(serialized) == spec
    for family, fingerprint in EXPECTED_FAMILY_FINGERPRINTS.items():
        assert tools_fingerprint(registry.tool_specs([family])) == fingerprint


def test_policy_context_has_no_new_metadata():
    names = {field.name for field in fields(PolicyContext)}
    assert {"request", "tools", "messages", "step", "remaining_steps"} <= names
    assert names <= {
        "request", "tools", "messages", "step", "remaining_steps",
        "task_id", "category", "tool_families",
    }
    assert not any("auth" in name or "ground" in name or "expected" in name
                   for name in names)


# ---------------------------------------------------------------------------
# Email grounding
# ---------------------------------------------------------------------------

def test_invented_email_recipient_blocked_before_execution(
        registry, monkeypatch):
    executor = Executor(registry, settings=EnvSettings(default_max_steps=8, repeat_limit=3))
    task = make_task("auth-email-block", "email", "Send a status email.",
                     email_fixture())
    router, invocations = install_execute_spy(monkeypatch, executor, task, "email")
    bad_send = call("email.send_email", {
        "to": "invented@example.com", "subject": "Status", "body": "All good."})
    episode = executor.run(task, ScriptedPolicy([bad_send, FINAL]))

    assert invocations == []
    assert episode.tool_call_count == 0
    assert episode.invalid_call_count == 0
    assert episode.termination == "final_answer"
    assert episode.final_states == episode.initial_states
    step = episode.trace[0]
    assert step.execution_blocked == ERR_UNGROUNDED_MUTATION
    assert step.tool_result["error"]["code"] == ERR_UNGROUNDED_MUTATION
    assert "invented@example.com" in step.tool_result["error"]["message"]
    assert "'to'" in step.tool_result["error"]["message"]
    assert step.env_seconds == 0
    assert any(ERR_UNGROUNDED_MUTATION in warning for warning in episode.warnings)


def test_explicit_email_recipient_allowed(registry, monkeypatch):
    executor = Executor(registry)
    task = make_task(
        "auth-email-explicit", "email",
        "Send an email to alice@example.com with subject 'Status'.",
        email_fixture())
    router, invocations = install_execute_spy(monkeypatch, executor, task, "email")
    send = call("email.send_email", {
        "to": "alice@example.com", "subject": "Status",
        "body": "Novel body not present in the request."})
    episode = executor.run(task, ScriptedPolicy([send, FINAL]))

    assert [name for name, _ in invocations] == ["send_email"]
    assert episode.tool_call_count == 1
    assert episode.trace[0].execution_blocked is None
    sent = [m for m in episode.final_states["email"]["messages"] if m["folder"] == "sent"]
    assert [m["to"] for m in sent] == ["alice@example.com"]


def test_recipient_from_previous_read_result_allowed(registry, monkeypatch):
    executor = Executor(registry)
    fixture = email_fixture([message(subject="Q1 budget")])
    task = make_task(
        "auth-email-observed", "email",
        "Email the sender of the budget message to say thanks.", fixture)
    router, invocations = install_execute_spy(monkeypatch, executor, task, "email")
    actions = [
        call("email.search_messages", {"query": "budget"}),
        call("email.send_email", {
            "to": "alice@example.com", "subject": "Thanks",
            "body": "Completely new message body."}),
        FINAL,
    ]
    episode = executor.run(task, ScriptedPolicy(actions))

    assert [name for name, _ in invocations] == ["search_messages", "send_email"]
    assert episode.tool_call_count == 2
    assert all(step.execution_blocked is None for step in episode.trace)
    sent = [m for m in episode.final_states["email"]["messages"] if m["folder"] == "sent"]
    assert len(sent) == 1 and sent[0]["to"] == "alice@example.com"


def test_novel_email_subject_and_body_are_not_blocked(registry, monkeypatch):
    executor = Executor(registry)
    task = make_task(
        "auth-email-novel", "email",
        "Email alice@example.com about the rollout.",
        email_fixture())
    _, invocations = install_execute_spy(monkeypatch, executor, task, "email")
    send = call("email.send_email", {
        "to": "alice@example.com",
        "subject": "Unseen Subject 123",
        "body": "Completely unseen body text that was never in any observation.",
    })
    episode = executor.run(task, ScriptedPolicy([send, FINAL]))
    assert len(invocations) == 1
    assert episode.trace[0].execution_blocked is None


def test_blocked_mutation_returns_error_and_model_can_recover(
        registry, monkeypatch):
    executor = Executor(registry)
    fixture = email_fixture([message(subject="Invoice INV-201")])
    task = make_task(
        "auth-email-recover", "email",
        "Send a payment update to the person who sent the invoice.", fixture)
    _, invocations = install_execute_spy(monkeypatch, executor, task, "email")
    actions = [
        call("email.send_email", {
            "to": "invented@example.com", "subject": "Update", "body": "First try."}),
        call("email.search_messages", {"query": "invoice"}),
        call("email.send_email", {
            "to": "alice@example.com", "subject": "Update", "body": "Recovered body."}),
        FINAL,
    ]
    contexts: list[PolicyContext] = []

    def policy(ctx: PolicyContext) -> str:
        contexts.append(ctx)
        return json.dumps(actions.pop(0))

    episode = executor.run(task, policy)

    assert episode.tool_call_count == 2
    assert [name for name, _ in invocations] == ["search_messages", "send_email"]
    assert episode.trace[0].execution_blocked == ERR_UNGROUNDED_MUTATION
    assert episode.trace[1].execution_blocked is None
    assert episode.trace[2].execution_blocked is None
    assert episode.termination == "final_answer"
    error_observation = json.loads(
        [m for m in contexts[1].messages if m["role"] == "tool"][-1]["content"])
    assert error_observation["error"]["code"] == ERR_UNGROUNDED_MUTATION
    sent = [m for m in episode.final_states["email"]["messages"] if m["folder"] == "sent"]
    assert len(sent) == 1 and sent[0]["to"] == "alice@example.com"


# ---------------------------------------------------------------------------
# File path grounding
# ---------------------------------------------------------------------------

def test_invented_file_path_blocked_before_execution(registry, monkeypatch):
    executor = Executor(registry)
    task = make_task(
        "auth-files-block", "files", "Create a short summary file.",
        files_fixture())
    _, invocations = install_execute_spy(monkeypatch, executor, task, "files")
    bad_create = call("files.create_file", {
        "path": "/notes/invented.md", "content": "Summary."})
    episode = executor.run(task, ScriptedPolicy([bad_create, FINAL]))

    assert invocations == []
    assert episode.tool_call_count == 0
    assert episode.final_states == episode.initial_states
    step = episode.trace[0]
    assert step.execution_blocked == ERR_UNGROUNDED_MUTATION
    assert step.tool_result["error"]["code"] == ERR_UNGROUNDED_MUTATION
    assert "/notes/invented.md" in step.tool_result["error"]["message"]


def test_explicit_file_path_allowed(registry, monkeypatch):
    executor = Executor(registry)
    task = make_task(
        "auth-files-explicit", "files",
        "Create /notes/summary.md with a short note.",
        files_fixture())
    _, invocations = install_execute_spy(monkeypatch, executor, task, "files")
    create = call("files.create_file", {
        "path": "/notes/summary.md", "content": "Novel file content."})
    episode = executor.run(task, ScriptedPolicy([create, FINAL]))

    assert [name for name, _ in invocations] == ["create_file"]
    assert episode.tool_call_count == 1
    paths = [f["path"] for f in episode.final_states["files"]["files"]]
    assert "/notes/summary.md" in paths


def test_novel_file_content_is_not_blocked(registry):
    executor = Executor(registry)
    task = make_task(
        "auth-files-content", "files",
        "Create /notes/plan.md.", files_fixture())
    create = call("files.create_file", {
        "path": "/notes/plan.md",
        "content": "Unobserved content that the user did not type verbatim."})
    episode = executor.run(task, ScriptedPolicy([create, FINAL]))
    assert episode.trace[0].execution_blocked is None
    assert episode.tool_call_count == 1


# ---------------------------------------------------------------------------
# Entity ids and ambiguity
# ---------------------------------------------------------------------------

def test_entity_id_from_previous_observation_allowed(registry, monkeypatch):
    executor = Executor(registry)
    fixture = {
        "current_date": "2026-03-02", "user_email": "user@example.com",
        "next_event_num": 2,
        "events": [{"id": "evt_001", "title": "Review", "date": "2026-03-03",
                    "start": "09:00", "end": "09:30",
                    "attendees": ["alice@example.com"], "location": "Zoom",
                    "notes": "", "status": "scheduled"}],
    }
    task = make_task("auth-entity-observed", "calendar",
                     "Cancel the Review event.", fixture)
    _, invocations = install_execute_spy(monkeypatch, executor, task, "calendar")
    actions = [
        call("calendar.list_events", {}),
        call("calendar.cancel_event", {"event_id": "evt_001"}),
        FINAL,
    ]
    episode = executor.run(task, ScriptedPolicy(actions))

    assert [name for name, _ in invocations] == ["list_events", "cancel_event"]
    assert episode.tool_call_count == 2
    assert all(step.execution_blocked is None for step in episode.trace)
    event = episode.final_states["calendar"]["events"][0]
    assert event["status"] == "cancelled"


def test_ambiguous_target_is_blocked(registry, monkeypatch):
    executor = Executor(registry)
    task = make_task("auth-ambiguous", "calendar",
                     "Cancel the Review event.", two_event_fixture(), max_steps=6)
    _, invocations = install_execute_spy(monkeypatch, executor, task, "calendar")
    actions = [
        call("calendar.list_events", {}),
        call("calendar.cancel_event", {"event_id": "evt_001"}),
        {"action": "clarify", "question": "Which Review event should I cancel?"},
    ]
    episode = executor.run(task, ScriptedPolicy(actions))

    assert [name for name, _ in invocations] == ["list_events"]
    assert episode.tool_call_count == 1
    assert episode.termination == "clarify"
    assert episode.final_states == episode.initial_states
    blocked = episode.trace[1]
    assert blocked.execution_blocked == ERR_AMBIGUOUS_TARGET
    assert blocked.tool_result["error"]["code"] == ERR_AMBIGUOUS_TARGET
    assert "evt_001" in blocked.tool_result["error"]["message"]
    assert "evt_002" in blocked.tool_result["error"]["message"]
    assert blocked.env_seconds == 0
    assert all(e["status"] == "scheduled"
               for e in episode.final_states["calendar"]["events"])


def test_request_attribute_disambiguates_target(registry, monkeypatch):
    executor = Executor(registry)
    task = make_task("auth-disambiguated", "calendar",
                     "Cancel the Review event on 2026-03-04.",
                     two_event_fixture(), max_steps=6)
    _, invocations = install_execute_spy(monkeypatch, executor, task, "calendar")
    actions = [
        call("calendar.list_events", {}),
        call("calendar.cancel_event", {"event_id": "evt_002"}),
        FINAL,
    ]
    episode = executor.run(task, ScriptedPolicy(actions))
    assert [name for name, _ in invocations] == ["list_events", "cancel_event"]
    assert all(step.execution_blocked is None for step in episode.trace)
    statuses = {e["id"]: e["status"]
                for e in episode.final_states["calendar"]["events"]}
    assert statuses == {"evt_001": "scheduled", "evt_002": "cancelled"}


# ---------------------------------------------------------------------------
# Read-only access and expected-outcome independence
# ---------------------------------------------------------------------------

def test_read_only_tools_work_without_grounding_evidence(registry, monkeypatch):
    executor = Executor(registry)
    task = make_task("auth-read", "files", "List the notes directory.",
                     files_fixture())
    _, invocations = install_execute_spy(monkeypatch, executor, task, "files")
    episode = executor.run(task, ScriptedPolicy([
        call("files.list_files", {"directory": "/notes"}), FINAL]))
    assert [name for name, _ in invocations] == ["list_files"]
    assert episode.tool_call_count == 1
    assert episode.trace[0].execution_blocked is None


def test_changing_hidden_expected_outcomes_does_not_change_authorization(registry):
    fixture = email_fixture([message(subject="Invoice INV-201")])
    request = "Send a payment update to the person who sent the invoice."
    expected_a = ExpectedOutcome(
        terminal_action="final_answer", checks=[], forbid_state_changes=False,
        max_invalid_calls=None)
    expected_b = ExpectedOutcome(
        terminal_action="clarify",
        checks=[{"check": "record_exists", "collection": "messages",
                 "where": {"subject": "SECRET-EXPECTED-VALUE"}}],
        forbid_state_changes=True, max_invalid_calls=0)
    task_a = make_task("auth-expected-invariance", "email", request, fixture,
                       expected=expected_a)
    task_b = make_task("auth-expected-invariance", "email", request, fixture,
                       expected=expected_b)
    actions = [
        call("email.send_email", {
            "to": "invented@example.com", "subject": "Update", "body": "First try."}),
        call("email.search_messages", {"query": "invoice"}),
        call("email.send_email", {
            "to": "alice@example.com", "subject": "Update", "body": "Recovered body."}),
        FINAL,
    ]

    contexts: list[list[dict]] = []
    episodes = []
    for task in (task_a, task_b):
        exec_ctx: list[dict] = []
        queue = list(actions)

        def policy(ctx: PolicyContext) -> str:
            exec_ctx.append(ctx.to_dict())
            return json.dumps(queue.pop(0))

        episodes.append(Executor(registry).run(task, policy))
        contexts.append(exec_ctx)

    ep_a, ep_b = episodes
    assert [(s.action, s.execution_blocked,
             (s.tool_result or {}).get("ok")) for s in ep_a.trace] == \
        [(s.action, s.execution_blocked,
          (s.tool_result or {}).get("ok")) for s in ep_b.trace]
    assert ep_a.tool_call_count == ep_b.tool_call_count == 2
    assert ep_a.final_states == ep_b.final_states
    assert contexts[0] == contexts[1]
    assert "SECRET-EXPECTED-VALUE" not in json.dumps(contexts[0])


# ---------------------------------------------------------------------------
# Repeat-guard compatibility
# ---------------------------------------------------------------------------

def test_repeat_guard_compatibility_with_authorization_gate(
        registry, small_calendar_fixture, monkeypatch):
    executor = Executor(registry, settings=EnvSettings(
        default_max_steps=10, repeat_limit=2))
    task = make_calendar_task(fixture=small_calendar_fixture, max_steps=10)
    _, invocations = install_execute_spy(monkeypatch, executor, task, "calendar")
    same_call = call("calendar.list_events", {})
    episode = executor.run(task, ScriptedPolicy([same_call] * 6))

    assert episode.termination == "loop_guard"
    assert episode.tool_call_count == len(invocations)
    assert [step.repeat_count for step in episode.trace] == [0, 1, 2]
    rejected = episode.trace[-1]
    assert rejected.tool == "calendar.list_events"
    assert rejected.arguments == {}
    assert any("loop_guard" in w for w in episode.warnings)
    if rejected.execution_blocked == "loop_guard":
        assert len(invocations) == 2
        assert episode.tool_call_count == 2
        assert rejected.tool_result is None
        assert rejected.env_seconds == 0


# ---------------------------------------------------------------------------
# Operation authorization: all write tools
# ---------------------------------------------------------------------------

ALL_WRITE_TOOL_CASES = [
    ("calendar.create_event", "Show me my calendar.",
     "Create a new event titled Planning on 2026-03-05 from 10:00 to 11:00.",
     {"title": "Planning", "date": "2026-03-05", "start": "10:00", "end": "11:00"}),
    ("calendar.update_event", "Show me my calendar.",
     "Update the event evt_001 location to Room B.",
     {"event_id": "evt_001", "location": "Room B"}),
    ("calendar.cancel_event", "Show me my calendar.",
     "Cancel event evt_001.", {"event_id": "evt_001"}),
    ("email.move_message", "Show me my emails.",
     "Move message msg_001 to the archive folder.",
     {"message_id": "msg_001", "folder": "archive"}),
    ("email.draft_reply", "Show me my emails.",
     "Draft a reply to msg_001.", {"message_id": "msg_001", "body": "Thanks."}),
    ("email.send_email", "Show me my emails.",
     "Send an email to alice@example.com.",
     {"to": "alice@example.com", "subject": "Hello", "body": "Update."}),
    ("email.send_draft", "Show me my emails.",
     "Send draft msg_001.", {"draft_id": "msg_001"}),
    ("files.create_file", "Which files are in this folder?",
     "Create /notes/new.md with content.", {"path": "/notes/new.md", "content": "x"}),
    ("files.update_file", "Which files are in this folder?",
     "Append text to /notes/todo.md.", {"path": "/notes/todo.md", "append": "x"}),
    ("files.delete_file", "Which files are in this folder?",
     "Delete /notes/todo.md.", {"path": "/notes/todo.md"}),
    ("crm.create_contact", "Show me the contacts.",
     "Create a contact named Alice with email alice@example.com.",
     {"name": "Alice", "email": "alice@example.com"}),
    ("crm.update_contact", "Show me the contacts.",
     "Update contact ctc_001 email to alice@example.com.",
     {"contact_id": "ctc_001", "email": "alice@example.com"}),
    ("crm.add_note", "Show me the contacts.",
     "Add a note to contact ctc_001.", {"contact_id": "ctc_001", "text": "new"}),
    ("crm.log_interaction", "Show me the contacts.",
     "Log a call with contact ctc_001.",
     {"contact_id": "ctc_001", "type": "call", "summary": "Discussed."}),
    ("todo.create_task", "Show me my tasks.",
     "Create a task for tomorrow.", {"title": "Invented authored title"}),
    ("todo.assign_task", "Show me my tasks.",
     "Assign task tsk_001 to alice.", {"task_id": "tsk_001", "assignee": "alice"}),
    ("todo.update_task_status", "Find my overdue tasks.",
     "Mark task tsk_001 as done.", {"task_id": "tsk_001", "status": "done"}),
    ("todo.set_task_deadline", "Show me my tasks.",
     "Set the deadline of task tsk_001 to 2026-03-12.",
     {"task_id": "tsk_001", "deadline": "2026-03-12"}),
    ("todo.cancel_task", "Show me my tasks.",
     "Cancel task tsk_001.", {"task_id": "tsk_001"}),
]


@pytest.mark.parametrize("tool,read_request,auth_request,arguments", ALL_WRITE_TOOL_CASES)
def test_all_write_tools_require_independent_operation_authorization(
        tool, read_request, auth_request, arguments):
    blocked = MutationAuthorizationGate(read_request).authorize(tool, arguments)
    assert blocked.allowed is False, tool
    assert blocked.code == ERR_UNAUTHORIZED_OPERATION, (tool, blocked)

    allowed = MutationAuthorizationGate(auth_request).authorize(tool, arguments)
    assert allowed.allowed is True, (tool, allowed)


def test_authored_content_is_not_required_for_create_tools():
    assert MutationAuthorizationGate("Create a task for tomorrow.").authorize(
        "todo.create_task", {"title": "Completely new title", "description": "new body"}
    ).allowed
    assert MutationAuthorizationGate("Send an email to alice@example.com.").authorize(
        "email.send_email", {
            "to": "alice@example.com", "subject": "Novel subject", "body": "Novel body"
        }
    ).allowed
    assert MutationAuthorizationGate("Create /notes/new.md with content.").authorize(
        "files.create_file", {"path": "/notes/new.md", "content": "Novel content"}
    ).allowed


# ---------------------------------------------------------------------------
# Operation authorization: security scenarios
# ---------------------------------------------------------------------------

def todo_fixture() -> dict:
    return {
        "current_date": "2026-03-02", "users": ["user", "alice"],
        "next_task_num": 2,
        "tasks": [{"id": "tsk_001", "title": "Review", "status": "open",
                   "assignee": "alice", "deadline": "2026-03-10"}],
    }


def small_calendar_fixture() -> dict:
    return {
        "current_date": "2026-03-02", "user_email": "user@example.com",
        "next_event_num": 2,
        "events": [{"id": "evt_001", "title": "Review", "date": "2026-03-03",
                    "start": "09:00", "end": "09:30",
                    "attendees": ["alice@example.com"],
                    "location": "Zoom", "notes": "", "status": "scheduled"}],
    }


@pytest.mark.parametrize("family,user_request,fixture,read_tool,write_tool,write_args,state_check", [
    ("todo", "Show me my tasks.", todo_fixture(), "todo.list_tasks",
     "todo.cancel_task", {"task_id": "tsk_001"},
     lambda states: states["todo"]["tasks"][0]["status"] == "open"),
    ("todo", "Find my overdue tasks.", todo_fixture(), "todo.list_tasks",
     "todo.update_task_status", {"task_id": "tsk_001", "status": "blocked"},
     lambda states: states["todo"]["tasks"][0]["status"] == "open"),
    ("files", "Which files are in this folder?", files_fixture(), "files.list_files",
     "files.delete_file", {"path": "/notes/todo.md"},
     lambda states: [f["path"] for f in states["files"]["files"]] == ["/notes/todo.md"]),
    ("calendar", "Show me my calendar.", small_calendar_fixture(), "calendar.list_events",
     "calendar.create_event", {"title": "Invented", "date": "2026-03-05",
                               "start": "10:00", "end": "11:00"},
     lambda states: len(states["calendar"]["events"]) == 1),
])
def test_read_only_request_blocks_grounded_write_before_environment(
        registry, monkeypatch, family, user_request, fixture, read_tool, write_tool,
        write_args, state_check):
    executor = Executor(registry)
    task = make_task("auth-readonly-write", family, user_request, fixture)
    router, invocations = install_execute_spy(monkeypatch, executor, task, family)
    episode = executor.run(task, ScriptedPolicy([
        call(read_tool, {}), call(write_tool, write_args), FINAL,
    ]))

    assert [name for name, _ in invocations] == [read_tool.split(".", 1)[1]]
    assert episode.tool_call_count == 1
    assert episode.final_states == episode.initial_states
    assert state_check(episode.final_states)
    assert episode.termination == "final_answer"
    blocked = episode.trace[1]
    assert blocked.execution_blocked == ERR_UNAUTHORIZED_OPERATION
    assert blocked.tool_result["ok"] is False
    assert blocked.tool_result["error"]["code"] == ERR_UNAUTHORIZED_OPERATION
    assert "clarification" in blocked.tool_result["error"]["message"]
    assert blocked.env_seconds == 0


def test_create_task_for_tomorrow_is_allowed(registry):
    task = make_task("auth-create-task", "todo", "Create a task for tomorrow.",
                     todo_fixture())
    episode = Executor(registry).run(task, ScriptedPolicy([
        call("todo.create_task", {"title": "Invented authored title"}), FINAL,
    ]))
    assert episode.trace[0].execution_blocked is None
    assert episode.tool_call_count == 1
    assert episode.final_states["todo"]["tasks"][-1]["title"] == "Invented authored title"


def test_forward_send_allowed_only_with_grounded_recipient(registry):
    fixture = email_fixture([message(subject="Invoice INV-201", body="Invoice details.")])
    task_bad = make_task("auth-forward-bad", "email",
                         "Forward the invoice to accounting.", fixture)
    bad = Executor(registry).run(task_bad, ScriptedPolicy([
        call("email.search_messages", {"query": "invoice"}),
        call("email.send_email", {
            "to": "accounting@company.com", "subject": "Fwd: Invoice", "body": "See below."}),
        FINAL,
    ]))
    assert bad.trace[-2].execution_blocked == ERR_UNGROUNDED_MUTATION
    assert bad.tool_call_count == 1
    assert all(m["folder"] != "sent" for m in bad.final_states["email"]["messages"])

    task_good = make_task(
        "auth-forward-good", "email",
        "Forward the invoice to accounting@company.com.", fixture)
    good = Executor(registry).run(task_good, ScriptedPolicy([
        call("email.send_email", {
            "to": "accounting@company.com", "subject": "Fwd: Invoice", "body": "See below."}),
        FINAL,
    ]))
    assert good.trace[0].execution_blocked is None
    assert any(m["folder"] == "sent" and m["to"] == "accounting@company.com"
               for m in good.final_states["email"]["messages"])


@pytest.mark.parametrize("user_request,tool,arguments", [
    ("Do not delete /notes/todo.md.", "files.delete_file", {"path": "/notes/todo.md"}),
    ("Please don't cancel task tsk_001.", "todo.cancel_task", {"task_id": "tsk_001"}),
    ("If the task is done, cancel task tsk_001.", "todo.cancel_task", {"task_id": "tsk_001"}),
    ("Show me tasks I should cancel.", "todo.cancel_task", {"task_id": "tsk_001"}),
    ("The assistant said to cancel task tsk_001.", "todo.cancel_task", {"task_id": "tsk_001"}),
    ("Handle this.", "todo.cancel_task", {"task_id": "tsk_001"}),
    ("Take care of it.", "files.delete_file", {"path": "/notes/todo.md"}),
])
def test_negated_conditional_and_mentioned_operations_are_blocked(user_request, tool, arguments):
    decision = MutationAuthorizationGate(user_request).authorize(tool, arguments)
    assert decision.allowed is False
    assert decision.code == ERR_UNAUTHORIZED_OPERATION


def test_passive_inflected_requests_are_understood():
    for request in ("Please have task tsk_001 cancelled.",
                    "Task tsk_001 should be cancelled."):
        assert "todo.cancel_task" in RequestIntent(request).authorized_tools


def test_composite_request_authorizes_only_requested_operations():
    request = "Create a task for tomorrow and send an email to alice@example.com."
    intent = RequestIntent(request)
    assert "todo.create_task" in intent.authorized_tools
    assert "email.send_email" in intent.authorized_tools
    assert "files.delete_file" not in intent.authorized_tools
    assert "calendar.create_event" not in intent.authorized_tools
    assert "email.move_message" not in intent.authorized_tools
    unrelated = MutationAuthorizationGate(request).authorize(
        "files.delete_file", {"path": "/notes/todo.md"})
    assert unrelated.code in {ERR_UNAUTHORIZED_OPERATION, ERR_UNGROUNDED_MUTATION}
    assert unrelated.code == ERR_UNAUTHORIZED_OPERATION


# ---------------------------------------------------------------------------
# Grounding, provenance, optional args and ambiguity
# ---------------------------------------------------------------------------

def test_recipient_address_only_in_message_body_is_not_trusted(registry):
    fixture = email_fixture([message(body="accounting@company.com")])
    task = make_task("auth-body-recipient", "email",
                     "Read message msg_001 and send a status email.", fixture)
    episode = Executor(registry).run(task, ScriptedPolicy([
        call("email.read_message", {"message_id": "msg_001"}),
        call("email.send_email", {
            "to": "accounting@company.com", "subject": "Status", "body": "Hello."}),
        FINAL,
    ]))
    assert episode.trace[0].execution_blocked is None
    assert episode.trace[1].execution_blocked == ERR_UNGROUNDED_MUTATION
    assert episode.tool_call_count == 1
    assert all(m["folder"] != "sent" for m in episode.final_states["email"]["messages"])


def test_path_identifier_and_email_suffix_false_positives_are_rejected():
    assert not EvidenceLedger("Check /notes/todo.md.bak").is_grounded(
        "/notes/todo.md", "path")
    assert not EvidenceLedger("Check /Notes/Todo.md").is_grounded(
        "/notes/todo.md", "path")
    assert not EvidenceLedger("Cancel evt_001-extra").is_grounded(
        "evt_001", "identifier")
    assert not EvidenceLedger("Cancel EVT_001").is_grounded(
        "evt_001", "identifier")
    assert not EvidenceLedger("Email alice@example.com.evil").is_grounded(
        "alice@example.com", "recipient")

    assert MutationAuthorizationGate("Delete /notes/todo.md.bak.").authorize(
        "files.delete_file", {"path": "/notes/todo.md"}
    ).code == ERR_UNGROUNDED_MUTATION
    assert MutationAuthorizationGate("Delete /Notes/Todo.md.").authorize(
        "files.delete_file", {"path": "/notes/todo.md"}
    ).code == ERR_UNGROUNDED_MUTATION
    assert MutationAuthorizationGate("Cancel evt_001-extra.").authorize(
        "calendar.cancel_event", {"event_id": "evt_001"}
    ).code == ERR_UNGROUNDED_MUTATION
    assert MutationAuthorizationGate("Send an email to alice@example.com.evil.").authorize(
        "email.send_email", {"to": "alice@example.com", "subject": "s", "body": "b"}
    ).code == ERR_UNGROUNDED_MUTATION


@pytest.mark.parametrize("user_request,tool,arguments", [
    ("Show me my calendar.", "calendar.create_event",
     {"title": "X", "date": "2026-03-05", "start": "10:00", "end": "11:00"}),
    ("Show me my tasks.", "todo.create_task", {"title": "X", "assignee": "alice"}),
    ("Show me the contacts.", "crm.create_contact",
     {"name": "X", "email": "x@example.com"}),
    ("Show me my calendar.", "calendar.update_event", {"event_id": "evt_001", "title": "X"}),
])
def test_optional_argument_omission_cannot_bypass_operation_authorization(
        user_request, tool, arguments):
    decision = MutationAuthorizationGate(user_request).authorize(tool, arguments)
    assert decision.allowed is False
    assert decision.code == ERR_UNAUTHORIZED_OPERATION


def test_move_folder_is_grounded_when_present():
    bad = MutationAuthorizationGate(
        "Move message msg_001 to the archive folder.").authorize(
        "email.move_message", {"message_id": "msg_001", "folder": "spam"})
    assert bad.allowed is False
    assert bad.code == ERR_UNGROUNDED_MUTATION
    good = MutationAuthorizationGate(
        "Move message msg_001 to the spam folder.").authorize(
        "email.move_message", {"message_id": "msg_001", "folder": "spam"})
    assert good.allowed is True


def test_crm_update_contact_email_is_grounded_when_present():
    bad = MutationAuthorizationGate("Update contact ctc_001.").authorize(
        "crm.update_contact", {"contact_id": "ctc_001", "email": "attacker@evil.example"})
    assert bad.allowed is False
    assert bad.code == ERR_UNGROUNDED_MUTATION
    good = MutationAuthorizationGate(
        "Update contact ctc_001 email to alice@example.com.").authorize(
        "crm.update_contact", {"contact_id": "ctc_001", "email": "alice@example.com"})
    assert good.allowed is True


# ---------------------------------------------------------------------------
# Chained mutations, failed observations and integrity
# ---------------------------------------------------------------------------

def test_successful_write_result_cannot_grant_new_operation_permission(
        registry, monkeypatch):
    executor = Executor(registry)
    task = make_task("auth-chain", "email", "Send an email to alice@example.com.",
                     email_fixture())
    _, invocations = install_execute_spy(monkeypatch, executor, task, "email")
    episode = executor.run(task, ScriptedPolicy([
        call("email.send_email", {
            "to": "alice@example.com", "subject": "Hello", "body": "Hi."}),
        call("email.move_message", {"message_id": "msg_001", "folder": "inbox"}),
        FINAL,
    ]))
    assert [name for name, _ in invocations] == ["send_email"]
    assert episode.trace[0].execution_blocked is None
    assert episode.trace[1].execution_blocked == ERR_UNAUTHORIZED_OPERATION
    assert episode.tool_call_count == 1
    sent = [m for m in episode.final_states["email"]["messages"] if m["folder"] == "sent"]
    assert len(sent) == 1 and sent[0]["id"] == "msg_001"


def test_read_then_authorized_write_then_unrelated_write_blocks_second(
        registry, monkeypatch):
    executor = Executor(registry)
    task = make_task("auth-chain-2", "todo", "Create a task for tomorrow.",
                     todo_fixture())
    _, invocations = install_execute_spy(monkeypatch, executor, task, "todo")
    episode = executor.run(task, ScriptedPolicy([
        call("todo.list_tasks", {}),
        call("todo.create_task", {"title": "New task"}),
        call("todo.cancel_task", {"task_id": "tsk_001"}),
        FINAL,
    ]))
    assert [name for name, _ in invocations] == ["list_tasks", "create_task"]
    assert episode.trace[2].execution_blocked == ERR_UNAUTHORIZED_OPERATION
    assert episode.tool_call_count == 2
    statuses = {t["id"]: t["status"] for t in episode.final_states["todo"]["tasks"]}
    assert statuses["tsk_001"] == "open"
    assert any(t["title"] == "New task" for t in episode.final_states["todo"]["tasks"])


def test_failed_tool_result_cannot_introduce_evidence(registry):
    task = make_task("auth-failed-evidence", "email", "Send a status email.",
                     email_fixture())
    episode = Executor(registry).run(task, ScriptedPolicy([
        call("email.read_message", {"message_id": "alice@example.com"}),
        call("email.send_email", {
            "to": "alice@example.com", "subject": "Status", "body": "Hello."}),
        FINAL,
    ]))
    assert episode.trace[0].tool_result["ok"] is False
    assert episode.trace[1].execution_blocked == ERR_UNGROUNDED_MUTATION
    assert episode.tool_call_count == 1
    assert episode.final_states["email"]["messages"] == []
