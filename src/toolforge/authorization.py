"""Pre-execution mutation authorization and deterministic grounding evidence.

Every write tool must pass two independent checks in :class:`MutationAuthorizationGate`:

1. **Operation authorization** — the original user request must explicitly
   request the operation category *and* the tool's object family.  This check is
   computed once from ``task.request`` only.  Tool observations, write results,
   benchmark expectations, verifier checks, and rewards are never read here.
2. **Argument grounding** — grounding-critical arguments must be supported by
   the original request or appropriate observed result fields.

The intent analyzer is deliberately conservative and deterministic.  It splits
requests into sentences and clauses, handles common request phrasings and
inflections, rejects negated and conditional action clauses, and fails closed
when it cannot establish authorization.  It is not a general natural-language
understanding system.

Supported patterns:
- imperative action verbs at the start of a clause, with polite/request cues
  such as ``please``, ``can you``, ``I need you to``, ``then`` and ``first``;
- composite clauses joined by punctuation, ``and`` or ``then``;
- base forms, common spelling variants (``canceled``/``cancelled``,
  ``retitle``/``retitled``) and selected passive request frames
  (``have X done``, ``ensure X is done``, ``X should be done``);
- operation-specific object-family terms (for example event/calendar, task,
  file/path, message/email) and explicit identifiers.

Known limitations (all fail closed to ``unauthorized_operation``):
- conditional sentences are never authorized automatically, even after a
  later observation; ask the user for an unconditional request;
- quoted text, declarative past-tense statements, questions, generic requests
  such as ``handle this``, and embedded mentions of an operation do not
  authorize writes;
- coreference, indirect paraphrases and unusual verb constructions may be
  rejected; this is preferred to accepting an unauthorized mutation;
- model-generated claims or tool results cannot add operation permissions.

Evidence may come only from the original request and successful tool results
already observed in the episode.  Failed calls and free-text content cannot
grant recipient evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ERR_UNGROUNDED_MUTATION = "ungrounded_mutation"
ERR_AMBIGUOUS_TARGET = "ambiguous_target"
ERR_UNAUTHORIZED_OPERATION = "unauthorized_operation"

# Operation categories (internal metadata; never model-visible).
OPERATION_CREATE = "create"
OPERATION_UPDATE = "update"
OPERATION_DELETE_CANCEL = "delete_cancel"
OPERATION_SEND = "send"
OPERATION_MOVE = "move"
OPERATION_ASSIGN = "assign"
OPERATION_DRAFT = "draft"
OPERATION_LOG_ADD = "log_add"
OPERATION_CATEGORIES = frozenset({
    OPERATION_CREATE, OPERATION_UPDATE, OPERATION_DELETE_CANCEL,
    OPERATION_SEND, OPERATION_MOVE, OPERATION_ASSIGN,
    OPERATION_DRAFT, OPERATION_LOG_ADD,
})

_GROUNDING_KINDS = frozenset({"identifier", "path", "recipient", "folder", "value"})
_ENTITY_LABEL_KEYS = frozenset({"name", "title", "subject", "path"})
_ADDRESS_KEYS = frozenset({
    "from", "to", "sender", "recipients", "recipient", "attendee", "attendees", "email", "emails",
})
_FOLDER_KEYS = frozenset({"folder", "folders"})


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).casefold()


def _normalize_path(value: str) -> str:
    # Files environment paths are case-sensitive.  Only normalize separators.
    return value.strip().replace("\\", "/")


def _normalize_identifier(value: str) -> str:
    return value.strip()


def _normalize_recipient(value: str) -> str:
    return value.strip().casefold()


def _normalize_folder(value: str) -> str:
    return value.strip().casefold()


def _looks_like_email(value: str) -> bool:
    return "@" in value and "." in value.rsplit("@", 1)[-1]


@dataclass(frozen=True)
class GroundingArg:
    """One write-tool argument that must be grounded before execution.

    ``kind`` controls which observable values can support the argument:

    - ``identifier``: an id returned under an id-like result field, or a value
      stated explicitly in the user request.  Case-sensitive matching.
    - ``path``: a path returned in a ``path`` field or stated in the request.
      Case-sensitive matching; separator normalization only.
    - ``recipient``: an address/name from address-bearing result fields or the
      request.  Free-text bodies/files/notes/descriptions are never trusted.
    - ``folder``: a folder name from a ``folder``/``folders`` result field or
      the request.
    - ``value``: a concrete string observed in a result or stated in the
      request (legacy/general purpose; not used by built-in write metadata).

    Free-text fields (email bodies, subjects, note text, file contents) are not
    grounding-critical and must not be listed here.
    """

    name: str
    kind: str = "identifier"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("GroundingArg.name must be a non-empty string")
        if self.kind not in _GROUNDING_KINDS:
            raise ValueError(
                f"GroundingArg.kind must be one of {sorted(_GROUNDING_KINDS)}, got {self.kind!r}"
            )


@dataclass(frozen=True)
class OperationRule:
    """Conservative request-matching rule for one write tool.

    ``verbs`` are canonical operation verbs from ``_BASE_VERBS``.  Scope terms
    are checked against request tokens and special features added by
    :func:`_request_context` (``<path>``, ``<email_address>``, ``<date_time>``,
    ``<evt_id>``, ``<tsk_id>``, ``<ctc_id>``, ``<msg_id>``).  ``verb_scopes`` and
    ``verb_required`` override the default scope/required sets for a verb.
    """

    category: str
    verbs: tuple[str, ...]
    scope_any: tuple[str, ...] = ()
    scope_none: tuple[str, ...] = ()
    required_any: tuple[str, ...] = ()
    verb_scopes: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    verb_required: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    rename_requires_two_paths: bool = False


def _scope_override(
    entries: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...], verb: str
) -> tuple[str, ...] | None:
    for verbs, terms in entries:
        if verb in verbs:
            return terms
    return None


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    code: str | None = None
    message: str | None = None


_ALLOWED = AuthorizationDecision(allowed=True)


@dataclass(frozen=True)
class ToolMetadata:
    """Internal read/write classification, operation category and grounding rules."""

    access: str = "read"                              # "read" | "write"
    grounding_args: tuple[GroundingArg, ...] = ()
    operation: str | None = None


# Explicit classification for every built-in tool. This mapping stays internal
# and does not change model-visible ToolSpec.to_dict() or grammar fingerprints.
TOOL_METADATA: dict[str, ToolMetadata] = {
    # calendar
    "calendar.list_events": ToolMetadata("read"),
    "calendar.find_free_slots": ToolMetadata("read"),
    "calendar.create_event": ToolMetadata(
        "write", (GroundingArg("attendees", "recipient"),), OPERATION_CREATE),
    "calendar.update_event": ToolMetadata(
        "write", (GroundingArg("event_id", "identifier"),
                  GroundingArg("attendees", "recipient")), OPERATION_UPDATE),
    "calendar.cancel_event": ToolMetadata(
        "write", (GroundingArg("event_id", "identifier"),), OPERATION_DELETE_CANCEL),
    "calendar.find_conflicts": ToolMetadata("read"),
    # email
    "email.search_messages": ToolMetadata("read"),
    "email.read_message": ToolMetadata("read"),
    "email.move_message": ToolMetadata(
        "write", (GroundingArg("message_id", "identifier"),
                  GroundingArg("folder", "folder")), OPERATION_MOVE),
    "email.draft_reply": ToolMetadata(
        "write", (GroundingArg("message_id", "identifier"),), OPERATION_DRAFT),
    "email.send_email": ToolMetadata(
        "write", (GroundingArg("to", "recipient"),), OPERATION_SEND),
    "email.send_draft": ToolMetadata(
        "write", (GroundingArg("draft_id", "identifier"),), OPERATION_SEND),
    # files
    "files.list_files": ToolMetadata("read"),
    "files.read_file": ToolMetadata("read"),
    "files.search_files": ToolMetadata("read"),
    "files.create_file": ToolMetadata(
        "write", (GroundingArg("path", "path"),), OPERATION_CREATE),
    "files.update_file": ToolMetadata(
        "write", (GroundingArg("path", "path"),), OPERATION_UPDATE),
    "files.delete_file": ToolMetadata(
        "write", (GroundingArg("path", "path"),), OPERATION_DELETE_CANCEL),
    # crm
    "crm.search_contacts": ToolMetadata("read"),
    "crm.get_company": ToolMetadata("read"),
    "crm.create_contact": ToolMetadata(
        "write", (GroundingArg("email", "recipient"),
                  GroundingArg("company_id", "identifier")), OPERATION_CREATE),
    "crm.update_contact": ToolMetadata(
        "write", (GroundingArg("contact_id", "identifier"),
                  GroundingArg("email", "recipient")), OPERATION_UPDATE),
    "crm.add_note": ToolMetadata(
        "write", (GroundingArg("contact_id", "identifier"),), OPERATION_LOG_ADD),
    "crm.log_interaction": ToolMetadata(
        "write", (GroundingArg("contact_id", "identifier"),), OPERATION_LOG_ADD),
    # sql (read-only environment)
    "sql.list_tables": ToolMetadata("read"),
    "sql.describe_table": ToolMetadata("read"),
    "sql.run_query": ToolMetadata("read"),
    # todo
    "todo.create_task": ToolMetadata("write", (), OPERATION_CREATE),
    "todo.list_tasks": ToolMetadata("read"),
    "todo.assign_task": ToolMetadata(
        "write", (GroundingArg("task_id", "identifier"),
                  GroundingArg("assignee", "recipient")), OPERATION_ASSIGN),
    "todo.update_task_status": ToolMetadata(
        "write", (GroundingArg("task_id", "identifier"),), OPERATION_UPDATE),
    "todo.set_task_deadline": ToolMetadata(
        "write", (GroundingArg("task_id", "identifier"),), OPERATION_UPDATE),
    "todo.cancel_task": ToolMetadata(
        "write", (GroundingArg("task_id", "identifier"),), OPERATION_DELETE_CANCEL),
}


TOOL_OPERATION_RULES: dict[str, OperationRule] = {
    "calendar.create_event": OperationRule(
        OPERATION_CREATE, ("create", "book", "schedule"),
        scope_any=("event", "events", "calendar", "appointment", "appointments",
                   "meeting", "meetings", "<evt_id>", "<date_time>"),
        verb_scopes=(
            (("book", "schedule"),
             ("event", "events", "calendar", "appointment", "appointments",
              "meeting", "meetings", "<evt_id>", "<date_time>")),
        ),
    ),
    "calendar.update_event": OperationRule(
        OPERATION_UPDATE,
        ("update", "change", "modify", "edit", "set", "rename", "retitle",
         "reschedule", "postpone", "shift", "move"),
        scope_any=("event", "events", "calendar", "appointment", "appointments", "<evt_id>"),
        verb_scopes=(
            (("rename", "retitle", "reschedule", "postpone", "shift", "move"),
             ("event", "events", "calendar", "appointment", "appointments",
              "meeting", "meetings", "<evt_id>")),
        ),
    ),
    "calendar.cancel_event": OperationRule(
        OPERATION_DELETE_CANCEL, ("cancel", "delete", "remove"),
        scope_any=("event", "events", "calendar", "appointment", "appointments",
                   "meeting", "meetings", "<evt_id>"),
    ),
    "email.move_message": OperationRule(
        OPERATION_MOVE, ("move", "archive", "file"),
        scope_any=("email", "emails", "mail", "mails", "message", "messages",
                   "msg_", "inbox", "folder", "folders", "<msg_id>"),
    ),
    "email.draft_reply": OperationRule(
        OPERATION_DRAFT, ("draft", "compose"),
        scope_any=("reply", "replies", "response", "responses", "email", "emails",
                   "mail", "mails", "message", "messages"),
    ),
    "email.send_email": OperationRule(
        OPERATION_SEND, ("send", "forward", "email"),
        scope_any=("email", "emails", "mail", "mails", "message", "messages",
                   "letter", "letters", "invoice", "invoices", "<email_address>"),
        scope_none=("draft", "drafts"),
        verb_scopes=(
            (("forward", "email"), ()),
        ),
    ),
    "email.send_draft": OperationRule(
        OPERATION_SEND, ("send", "forward"),
        required_any=("draft", "drafts"),
    ),
    "files.create_file": OperationRule(
        OPERATION_CREATE, ("create", "add", "write", "rename"),
        scope_any=("file", "files", "document", "documents", "note", "notes", "<path>"),
        rename_requires_two_paths=True,
    ),
    "files.update_file": OperationRule(
        OPERATION_UPDATE, ("update", "edit", "modify", "change", "replace",
                           "append", "overwrite", "write"),
        scope_any=("file", "files", "document", "documents", "<path>"),
        verb_scopes=(
            (("replace", "append", "overwrite", "write"),
             ("file", "files", "document", "documents", "note", "notes", "<path>")),
        ),
    ),
    "files.delete_file": OperationRule(
        OPERATION_DELETE_CANCEL, ("delete", "remove", "erase", "rename"),
        scope_any=("file", "files", "document", "documents", "<path>"),
        rename_requires_two_paths=True,
    ),
    "crm.create_contact": OperationRule(
        OPERATION_CREATE, ("create", "add", "register"),
        scope_any=("contact", "contacts", "client", "clients", "customer",
                   "customers", "crm"),
        scope_none=("note", "notes", "interaction", "interactions"),
    ),
    "crm.update_contact": OperationRule(
        OPERATION_UPDATE, ("update", "change", "edit", "modify", "set"),
        scope_any=("contact", "contacts", "client", "clients", "customer",
                   "customers", "crm", "<ctc_id>"),
    ),
    "crm.add_note": OperationRule(
        OPERATION_LOG_ADD, ("add", "write", "append"),
        scope_any=("note", "notes"),
        required_any=("contact", "contacts", "ctc_", "crm", "client", "clients",
                      "company", "companies", "<ctc_id>"),
    ),
    "crm.log_interaction": OperationRule(
        OPERATION_LOG_ADD, ("log", "record"),
        scope_any=("interaction", "interactions", "call", "calls", "email",
                   "emails", "meeting", "meetings", "demo", "demos",
                   "contact", "contacts", "<ctc_id>"),
    ),
    "todo.create_task": OperationRule(
        OPERATION_CREATE, ("create", "add"),
        scope_any=("task", "tasks", "todo", "todos", "<tsk_id>"),
    ),
    "todo.assign_task": OperationRule(
        OPERATION_ASSIGN, ("assign", "reassign"),
        scope_any=("task", "tasks", "todo", "todos", "<tsk_id>"),
    ),
    "todo.update_task_status": OperationRule(
        OPERATION_UPDATE, ("update", "change", "set", "put", "move", "mark",
                           "close", "reopen", "complete", "finish"),
        scope_any=("task", "tasks", "todo", "todos", "<tsk_id>"),
        verb_required=(
            (("update", "change", "set", "put", "move"),
             ("status", "statuses", "open", "in_progress", "blocked", "done",
              "cancelled", "canceled", "completed", "closed")),
        ),
    ),
    "todo.set_task_deadline": OperationRule(
        OPERATION_UPDATE, ("set", "push", "change", "update", "move", "extend", "postpone"),
        scope_any=("task", "tasks", "todo", "todos", "<tsk_id>"),
        required_any=("deadline", "deadlines", "due"),
    ),
    "todo.cancel_task": OperationRule(
        OPERATION_DELETE_CANCEL, ("cancel", "delete", "remove"),
        scope_any=("task", "tasks", "todo", "todos", "<tsk_id>"),
    ),
}


def tool_metadata(tool_name: str) -> ToolMetadata:
    """Return internal metadata for a qualified tool name; fail loudly if absent."""
    try:
        return TOOL_METADATA[tool_name]
    except KeyError as exc:
        raise KeyError(
            f"No authorization metadata registered for tool {tool_name!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Deterministic request intent analysis
# ---------------------------------------------------------------------------

_QUOTED_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|(?<![A-Za-z0-9])'(?:\\.|[^'\\])*'(?![A-Za-z0-9])"
    r"|“[^”]*”|‘[^’]*’"
)

_CONTRACTION_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan't\b", re.I), "can not"),
    (re.compile(r"\bcannot\b", re.I), "can not"),
    (re.compile(r"\bwon't\b", re.I), "will not"),
    (re.compile(r"\bi['’]d\b", re.I), "i would"),
    (re.compile(r"\bi['’]ll\b", re.I), "i will"),
    (re.compile(r"\bi['’]m\b", re.I), "i am"),
    (re.compile(r"\bi['’]ve\b", re.I), "i have"),
    (re.compile(r"\b([a-z]+)n['’]t\b", re.I), r"\1 not"),
)

_BASE_VERBS: dict[str, str] = {
    "create": "create", "add": "add", "register": "register",
    "update": "update", "change": "change", "modify": "modify", "edit": "edit",
    "set": "set", "rename": "rename", "retitle": "retitle",
    "reschedule": "reschedule", "postpone": "postpone", "shift": "shift",
    "move": "move", "archive": "archive", "file": "file",
    "cancel": "cancel", "delete": "delete", "remove": "remove", "erase": "erase",
    "send": "send", "forward": "forward", "email": "email",
    "draft": "draft", "compose": "compose",
    "book": "book", "schedule": "schedule",
    "replace": "replace", "append": "append", "overwrite": "overwrite", "write": "write",
    "assign": "assign", "reassign": "reassign",
    "mark": "mark", "close": "close", "reopen": "reopen", "complete": "complete",
    "finish": "finish", "push": "push", "extend": "extend", "put": "put",
    "log": "log", "record": "record",
}

# Past-participle forms used in explicit passive request frames.
_PASSIVE_FORMS: dict[str, str] = {
    "created": "create", "added": "add", "registered": "register",
    "updated": "update", "changed": "change", "modified": "modify", "edited": "edit",
    "renamed": "rename", "retitled": "retitle", "rescheduled": "reschedule",
    "postponed": "postpone", "shifted": "shift", "moved": "move", "archived": "archive",
    "filed": "file", "cancelled": "cancel", "canceled": "cancel",
    "deleted": "delete", "removed": "remove", "erased": "erase",
    "sent": "send", "forwarded": "forward", "emailed": "email",
    "drafted": "draft", "composed": "compose", "booked": "book", "scheduled": "schedule",
    "replaced": "replace", "appended": "append", "overwritten": "overwrite",
    "written": "write", "assigned": "assign", "reassigned": "reassign",
    "marked": "mark", "closed": "close", "reopened": "reopen",
    "completed": "complete", "finished": "finish", "pushed": "push",
    "extended": "extend", "logged": "log", "recorded": "record",
}

_FILLERS = frozenset({
    "please", "kindly", "then", "first", "next", "also", "just", "immediately",
    "now", "away", "right", "finally", "again", "simply", "only",
})
_REQUEST_CUES: tuple[tuple[str, ...], ...] = (
    ("can", "you"), ("could", "you"), ("would", "you"), ("will", "you"),
    ("do", "you", "mind"), ("would", "you", "mind"),
    ("i", "want", "you", "to"), ("i", "need", "you", "to"),
    ("i", "would", "like", "you", "to"), ("i", "want", "to"),
    ("i", "need", "to"), ("i", "would", "like", "to"),
    ("go", "ahead", "and"), ("help", "me"), ("see", "to", "it", "that"),
)
_QUERY_HEADS = frozenset({
    "show", "shows", "list", "lists", "find", "finds", "search", "searches",
    "read", "reads", "tell", "explain", "describe", "report", "check", "look",
    "count", "display", "summarize", "summarise", "give", "get", "retrieve",
    "know", "confirm", "verify", "ask", "whether", "what", "which", "when",
    "where", "who", "why", "how", "is", "are", "was", "were", "do", "does",
    "did", "can", "could", "would", "should", "may", "might", "will", "take",
})
_NEGATORS = frozenset({
    "not", "never", "no", "without", "avoid", "stop", "refrain",
    "neither", "nor", "dont", "doesnt", "didnt", "cant", "wont",
})
_CONDITIONAL_RE = re.compile(
    r"\b(?:if|unless|once|whenever|when|provided(?:\s+that)?|assuming(?:\s+that)?|in\s+case)\b",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?:[!?]+|;|\n+|\.(?![A-Za-z0-9])|:(?=\s))")
_CLAUSE_SPLIT_RE = re.compile(r"\s*,\s*|\b(?:and|then|but)\b|(?<!\d):(?!\d)")

_TOKEN_RE = re.compile(r"[a-z0-9_./@-]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+")
_PATH_RE = re.compile(r"(?<![A-Za-z0-9_./\\-])/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_ID_FEATURES = (
    ("<evt_id>", re.compile(r"\bevt_\d+\b")),
    ("<tsk_id>", re.compile(r"\btsk_\d+\b")),
    ("<ctc_id>", re.compile(r"\bctc_\d+\b")),
    ("<msg_id>", re.compile(r"\bmsg_\d+\b")),
)


def _mask_quoted(text: str) -> str:
    return _QUOTED_RE.sub(" __quoted__ ", text)


def _prepare_text(text: str) -> str:
    masked = _mask_quoted(text.replace("’", "'"))
    for pattern, replacement in _CONTRACTION_REPLACEMENTS:
        masked = pattern.sub(replacement, masked)
    return masked.lower()


def _extract_emails(text: str) -> set[str]:
    out: set[str] = set()
    for match in _EMAIL_RE.finditer(text):
        token = match.group(0).strip(".,;:!?)]}")
        if token:
            out.add(_normalize_recipient(token))
    return out


def _extract_paths(text: str) -> list[str]:
    text = text.replace("\\", "/")
    out: list[str] = []
    for match in _PATH_RE.finditer(text):
        token = match.group(0).rstrip(".,;:!?)]}")
        if token and token != "/":
            out.append(_normalize_path(token))
    return out


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _request_context(raw_request: str) -> dict[str, Any]:
    prepared = _prepare_text(raw_request)
    request_tokens = _tokens(prepared)
    raw_emails = _extract_emails(raw_request)
    raw_paths = _extract_paths(raw_request)
    features = set(request_tokens)
    if raw_emails:
        features.add("<email_address>")
    if raw_paths:
        features.add("<path>")
    if _DATE_RE.search(raw_request) or _TIME_RE.search(raw_request):
        features.add("<date_time>")
    for marker, pattern in _ID_FEATURES:
        if pattern.search(raw_request):
            features.add(marker)
    return {
        "raw": raw_request,
        "prepared": prepared,
        "tokens": request_tokens,
        "features": features,
        "emails": raw_emails,
        "paths": raw_paths,
        "path_count": len(raw_paths),
    }


def _strip_cues(tokens: list[str]) -> list[str]:
    tokens = list(tokens)
    changed = True
    while tokens and changed:
        changed = False
        while tokens and tokens[0] in _FILLERS:
            tokens.pop(0)
            changed = True
        for cue in _REQUEST_CUES:
            if len(tokens) >= len(cue) and tuple(tokens[:len(cue)]) == cue:
                tokens = tokens[len(cue):]
                changed = True
                break
    while tokens and tokens[0] in _FILLERS:
        tokens.pop(0)
    return tokens


def _match_rule(
    rule: OperationRule,
    verb: str,
    clause_tokens: list[str],
    ctx: dict[str, Any],
) -> bool:
    if verb not in rule.verbs:
        return False
    scope_any = _scope_override(rule.verb_scopes, verb)
    if scope_any is None:
        scope_any = rule.scope_any
    scope_none = rule.scope_none
    required_any = _scope_override(rule.verb_required, verb)
    if required_any is None:
        required_any = rule.required_any

    haystack = set(ctx["features"])
    haystack.update(clause_tokens)
    clause_set = set(clause_tokens)
    if scope_none and any(term in clause_set for term in scope_none):
        return False
    if scope_any and not any(term in haystack for term in scope_any):
        return False
    if required_any and not any(term in haystack for term in required_any):
        return False
    if rule.rename_requires_two_paths and verb == "rename" and ctx["path_count"] < 2:
        return False
    return True


def _matched_tools_for_verb(
    verb: str, clause_tokens: list[str], ctx: dict[str, Any], *, fallback_all: bool = False
) -> set[str]:
    matched = {
        tool_name
        for tool_name, rule in TOOL_OPERATION_RULES.items()
        if _match_rule(rule, verb, clause_tokens, ctx)
    }
    if fallback_all and not matched:
        matched = {
            tool_name
            for tool_name, rule in TOOL_OPERATION_RULES.items()
            if verb in rule.verbs
        }
    return matched


def _negated_verbs(tokens: list[str]) -> set[str]:
    found: set[str] = set()
    for index, token in enumerate(tokens):
        if token not in _NEGATORS:
            continue
        for lookahead in tokens[index + 1:index + 6]:
            if lookahead in _NEGATORS or lookahead in {"to", "the", "a", "an", "any", "be"}:
                continue
            verb = _BASE_VERBS.get(lookahead) or _PASSIVE_FORMS.get(lookahead)
            if verb:
                found.add(verb)
                break
            # Stop after a content word that is not an operation verb.
            if lookahead not in {"please", "file", "event", "task", "message", "contact"}:
                break
    return found


def _passive_verb(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    starts = (
        ("ensure",), ("make", "sure"), ("see", "that"), ("ensure", "that"),
        ("have",), ("get",),
    )
    for prefix in starts:
        if tuple(tokens[:len(prefix)]) != prefix:
            continue
        body = tokens[len(prefix):]
        for index, token in enumerate(body):
            if token in _PASSIVE_FORMS:
                if any(t in _NEGATORS for t in body[:index]):
                    return None
                return _PASSIVE_FORMS[token]
    # Modal passive request: "task tsk_001 should be cancelled".
    modal_re = re.compile(r"\b(?:should|must|needs? to|has to|have to|ought to)\s+be\b")
    prepared = " ".join(tokens)
    match = modal_re.search(prepared)
    if match:
        rest = prepared[match.end():].split()
        for index, token in enumerate(rest):
            if token in _NEGATORS:
                return None
            if token in _PASSIVE_FORMS:
                return _PASSIVE_FORMS[token]
            break
    # Explicit desire frame: "I want the task cancelled".
    if tuple(tokens[:2]) in (("i", "want"), ("i", "need")) or tuple(tokens[:3]) == ("i", "would", "like"):
        starts_at = 2 if tuple(tokens[:2]) in (("i", "want"), ("i", "need")) else 3
        body = tokens[starts_at:]
        if body and body[0] != "to":
            for index, token in enumerate(body):
                if token in _NEGATORS:
                    return None
                if token in _PASSIVE_FORMS:
                    return _PASSIVE_FORMS[token]
    return None


def _analyze_clause(
    tokens: list[str], ctx: dict[str, Any]
) -> tuple[set[str], set[str]]:
    """Return (authorized_tools, denied_tools) for one clause."""
    tokens = _strip_cues(tokens)
    if not tokens:
        return set(), set()

    denied: set[str] = set()
    for verb in _negated_verbs(tokens):
        denied.update(_matched_tools_for_verb(verb, tokens, ctx, fallback_all=True))

    # Query/read-only clauses never authorize a write.  Negations were already
    # recorded above, so "do not delete ..." remains denied.
    if tokens[0] in _QUERY_HEADS:
        return set(), denied

    canonical: str | None = None
    negated_action = False

    passive = _passive_verb(tokens)
    if passive is not None:
        canonical = passive
        # Locate the passive token to check negation before it.
        for index, token in enumerate(tokens):
            if _PASSIVE_FORMS.get(token) == passive:
                if any(t in _NEGATORS for t in tokens[:index]):
                    negated_action = True
                break
    elif tokens[0] in _BASE_VERBS:
        canonical = _BASE_VERBS[tokens[0]]
        if any(t in _NEGATORS for t in tokens[:1]):
            negated_action = True

    if canonical is None:
        return set(), denied
    matched = _matched_tools_for_verb(canonical, tokens, ctx)
    if negated_action:
        denied.update(matched or _matched_tools_for_verb(canonical, tokens, ctx, fallback_all=True))
        return set(), denied
    return matched, denied


class RequestIntent:
    """Deterministic operation permissions derived exclusively from the request."""

    def __init__(self, request: str) -> None:
        self.request = request
        self._ctx = _request_context(request)
        self.authorized_tools, self.denied_tools = self._analyze()

    def _analyze(self) -> tuple[frozenset[str], frozenset[str]]:
        authorized: set[str] = set()
        denied: set[str] = set()
        conditional_blocked: set[str] = set()
        for sentence in _SENTENCE_SPLIT_RE.split(self._ctx["prepared"]):
            sentence = sentence.strip()
            if not sentence:
                continue
            conditional = _CONDITIONAL_RE.search(sentence) is not None
            for clause in _CLAUSE_SPLIT_RE.split(sentence):
                clause_tokens = _tokens(clause)
                if not clause_tokens:
                    continue
                if conditional:
                    allowed, clause_denied = _analyze_clause(clause_tokens, self._ctx)
                    conditional_blocked.update(allowed)
                    denied.update(clause_denied)
                else:
                    allowed, clause_denied = _analyze_clause(clause_tokens, self._ctx)
                    authorized.update(allowed)
                    denied.update(clause_denied)
        # A prohibition or conditional occurrence wins over an affirmative use.
        authorized -= denied
        authorized -= conditional_blocked
        return frozenset(authorized), frozenset(denied)


# ---------------------------------------------------------------------------
# Evidence ledger
# ---------------------------------------------------------------------------

def _string_values(value: Any) -> list[str]:
    """Collect scalar string leaves from an observed tool output value."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(_string_values(item))
        return out
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_string_values(item))
        return out
    return []


class EvidenceLedger:
    """Values observable from the user request and prior successful tools."""

    def __init__(self, request: str) -> None:
        self._raw_request = request
        self._request_text = _normalize_text(request.replace("\\", "/"))
        self._request_emails = _extract_emails(request)
        self._request_paths = set(_extract_paths(request))
        self._values: set[str] = set()
        self._identifiers: set[str] = set()
        self._paths: set[str] = set()
        self._recipients: set[str] = set()
        self._folders: set[str] = set()
        # case-sensitive entity id -> {"display": original id, "fields": normalized field values}
        self._entities: dict[str, dict[str, Any]] = {}
        # normalized label (title/name/subject/path) -> set of case-sensitive entity ids
        self._labels: dict[str, set[str]] = {}

    # -- request matching ---------------------------------------------------

    def _mentioned_in_request_attr(self, normalized_value: str) -> bool:
        if not normalized_value:
            return False
        pattern = (r"(?<![0-9a-z_])" + re.escape(normalized_value)
                   + r"(?![0-9a-z_])")
        return re.search(pattern, self._request_text) is not None

    def _request_mentions_identifier(self, value: str) -> bool:
        if not value:
            return False
        pattern = r"(?<![A-Za-z0-9_-])" + re.escape(value) + r"(?![A-Za-z0-9_-])"
        return re.search(pattern, self._raw_request) is not None

    def _request_mentions_name(self, value: str) -> bool:
        if not value.strip():
            return False
        text = self._raw_request.replace("’", "'").casefold()
        pattern = (r"(?<![a-z0-9_@.-])" + re.escape(value.strip().casefold())
                   + r"(?![a-z0-9_@-]|\.[a-z0-9])")
        return re.search(pattern, text) is not None

    def _request_mentions_folder(self, normalized: str) -> bool:
        if not normalized:
            return False
        pattern = r"(?<![a-z0-9_])" + re.escape(normalized) + r"(?![a-z0-9_])"
        return re.search(pattern, _prepare_text(self._raw_request)) is not None

    # -- observation collection --------------------------------------------

    def record_tool_output(self, output: Any) -> None:
        """Add one successful tool output to the observable evidence."""
        self._collect(output)

    def _collect(self, value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                self._collect(item)
            return
        if not isinstance(value, dict):
            return

        entity_id: str | None = None
        if isinstance(value.get("id"), str):
            entity_id = _normalize_identifier(value["id"])
            record = self._entities.setdefault(
                entity_id, {"display": value["id"], "fields": set()}
            )
        else:
            record = None

        for key, item in value.items():
            key_l = str(key).casefold()
            if key_l in _ADDRESS_KEYS or key_l.endswith("_email"):
                for leaf in _string_values(item):
                    if leaf.strip():
                        self._recipients.add(_normalize_recipient(leaf))
            if key_l in _FOLDER_KEYS:
                for leaf in _string_values(item):
                    if leaf.strip():
                        self._folders.add(_normalize_folder(leaf))

            if isinstance(item, str):
                norm = _normalize_text(item)
                self._values.add(norm)
                if entity_id and record is not None:
                    record["fields"].add(norm)
                if key_l == "id" or key_l.endswith("_id"):
                    self._identifiers.add(_normalize_identifier(item))
                elif key_l == "path":
                    self._paths.add(_normalize_path(item))
                    if entity_id and record is not None:
                        record["fields"].add(_normalize_path(item).casefold())
                elif entity_id and key_l in _ENTITY_LABEL_KEYS:
                    self._labels.setdefault(norm, set()).add(entity_id)
            elif isinstance(item, (dict, list)):
                if entity_id and record is not None:
                    for leaf in _string_values(item):
                        record["fields"].add(_normalize_text(leaf))
                self._collect(item)

    # -- grounding checks ---------------------------------------------------

    def is_grounded(self, value: str, kind: str) -> bool:
        if kind == "identifier":
            val = _normalize_identifier(value)
            return self._request_mentions_identifier(val) or val in self._identifiers
        if kind == "path":
            val = _normalize_path(value)
            return val in self._request_paths or val in self._paths
        if kind == "recipient":
            if _looks_like_email(value):
                norm = _normalize_recipient(value)
                return norm in self._request_emails or norm in self._recipients
            return (self._request_mentions_name(value)
                    or _normalize_recipient(value) in self._recipients)
        if kind == "folder":
            norm = _normalize_folder(value)
            return self._request_mentions_folder(norm) or norm in self._folders
        normalized = _normalize_text(value)
        return self._mentioned_in_request_attr(normalized) or normalized in self._values

    def _filter_candidates_by_request(
        self, label: str, candidate_ids: set[str]
    ) -> set[str]:
        """Narrow an ambiguous label using other attributes named in the request."""
        matching = set()
        for entity_id in candidate_ids:
            record = self._entities.get(entity_id)
            if not record:
                continue
            if any(field != label and self._mentioned_in_request_attr(field)
                   for field in record["fields"]):
                matching.add(entity_id)
        return matching if matching else set(candidate_ids)

    def ambiguous_candidates(self, value: str, kind: str) -> list[str]:
        """Return candidate ids when a target is observed but ambiguous."""
        if kind != "identifier":
            return []
        ident = _normalize_identifier(value)
        if self._request_mentions_identifier(ident):
            return []  # explicit target id supplied by the user

        normalized_label = _normalize_text(value)
        if normalized_label in self._labels:
            candidates = self._filter_candidates_by_request(
                normalized_label, self._labels[normalized_label]
            )
            if len(candidates) > 1:
                return sorted(candidates)

        ambiguous: set[str] = set()
        for label, ids in self._labels.items():
            if ident not in ids or not self._mentioned_in_request_attr(label):
                continue
            candidates = self._filter_candidates_by_request(label, ids)
            if ident in candidates and len(candidates) > 1:
                ambiguous.update(candidates)
        return sorted(ambiguous)

    def display_identifier(self, normalized_id: str) -> str:
        record = self._entities.get(normalized_id)
        return str(record["display"]) if record else normalized_id


class MutationAuthorizationGate:
    """Authorize write operations against the request and observable evidence."""

    def __init__(self, request: str) -> None:
        self.request = request
        self.intent = RequestIntent(request)
        self.ledger = EvidenceLedger(request)

    def record_executed_result(self, output: Any) -> None:
        # Observations may add identity evidence, never operation permissions.
        self.ledger.record_tool_output(output)

    def authorize(self, tool_name: str, arguments: dict[str, Any]) -> AuthorizationDecision:
        metadata = tool_metadata(tool_name)
        if metadata.access != "write":
            return _ALLOWED

        if tool_name not in self.intent.authorized_tools:
            return AuthorizationDecision(
                allowed=False,
                code=ERR_UNAUTHORIZED_OPERATION,
                message=(
                    f"Mutation blocked: the user request does not explicitly authorize "
                    f"the operation for {tool_name!r}. Ask the user for confirmation "
                    "or clarification before performing this operation."
                ),
            )

        for requirement in metadata.grounding_args:
            if requirement.name not in arguments or arguments[requirement.name] is None:
                # Absent optional arguments have no value to ground. Required
                # arguments were already checked by schema validation, and the
                # operation authorization check above still applies.
                continue
            value = arguments[requirement.name]
            values = value if isinstance(value, list) else [value]
            for item in values:
                if not isinstance(item, str):
                    continue  # schema validation rejects wrong types first
                candidates = self.ledger.ambiguous_candidates(item, requirement.kind)
                if candidates:
                    shown = ", ".join(
                        self.ledger.display_identifier(candidate) for candidate in candidates
                    )
                    return AuthorizationDecision(
                        allowed=False,
                        code=ERR_AMBIGUOUS_TARGET,
                        message=(
                            f"Mutation blocked: {requirement.name} target {item!r} is "
                            f"ambiguous because multiple observed candidates match "
                            f"({shown}). Disambiguate with a read tool or ask the user "
                            "which target to use."
                        ),
                    )
                if not self.ledger.is_grounded(item, requirement.kind):
                    return AuthorizationDecision(
                        allowed=False,
                        code=ERR_UNGROUNDED_MUTATION,
                        message=(
                            f"Mutation blocked: argument {requirement.name!r} with value "
                            f"{item!r} is not grounded in the user request or any prior "
                            "tool result. Find the value with a read tool, ask the user "
                            "for clarification, or use an exact value from the request."
                        ),
                    )
        return _ALLOWED
