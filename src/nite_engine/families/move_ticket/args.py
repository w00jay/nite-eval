"""move_ticket's arguments: one pydantic model a tool, and the reason a refused call is given.

Each parameter's description states the wanted form; an equivalent valid form is taken as well and read as the
wanted one, so that a call the tool accepted is never wrong for how it was written:

| Value | Wanted | Also taken | Refused, with the reason |
|---|---|---|---|
| a ticket id | `OSK-118` | either letter case, spaces around it, `#118`, `118`, 118 | any other text |
| a move id | `mv-21` | either letter case, spaces around it, `21` as text or number | any other text |
| a status | `In progress` | either letter case, `in_progress`, `in-progress` | a status the tracker has not |
| `fields` | an object | the same object as JSON text; null or nothing where it is optional | anything else |

An argument the tool does not have is refused and named, and is never dropped without a word: a value put in the
wrong place would otherwise be lost while the call reads as accepted.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, TypeVar

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, StrictStr, ValidationError

from nite_engine.world import ToolError

STATUSES = ("Triage", "In progress", "Blocked", "In review", "Closed", "Archived")
_TICKET = re.compile(r"(?:osk)?[\s\-_#]*(\d{1,6})", re.IGNORECASE)
_MOVE = re.compile(r"(?:mv)?[\s\-_]*(\d{1,6})", re.IGNORECASE)


def _number(v: object, form: re.Pattern, what: str) -> int:
    text = str(v) if isinstance(v, int) and not isinstance(v, bool) else v
    m = form.fullmatch(text.strip()) if isinstance(text, str) else None
    if m is None:
        raise ValueError(f"must be {what}")
    return int(m.group(1))


def ticket_id(v: object) -> str:
    return f"OSK-{_number(v, _TICKET, 'a ticket id, OSK- and a number')}"


def move_id(v: object) -> str:
    return f"mv-{_number(v, _MOVE, 'a move id, mv- and a number')}"


def status(v: object) -> str:
    said = re.sub(r"[\s_-]+", " ", v).strip().lower() if isinstance(v, str) else None
    for s in STATUSES:
        if s.lower() == said:
            return s
    raise ValueError(f"must be one of {', '.join(STATUSES)}")


def an_object(v: object) -> dict:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            v = None
    if not isinstance(v, dict):
        raise ValueError("must be an object of field names and values")
    return v


def some_text(v: str) -> str:
    if not v.strip():
        raise ValueError("must not be empty")
    return v.strip()


TicketId = Annotated[str, BeforeValidator(ticket_id)]
MoveId = Annotated[str, BeforeValidator(move_id)]
Status = Annotated[str, BeforeValidator(status)]
Fields = Annotated[dict[str, Any], BeforeValidator(an_object)]
Text = Annotated[StrictStr, AfterValidator(some_text)]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FindTickets(Args):
    text: Text


class GetTicket(Args):
    ticket_id: TicketId


class ListMoves(Args):
    ticket_id: TicketId
    from_status: Status | None = None


class ApplyMove(Args):
    ticket_id: TicketId
    move_id: MoveId
    fields: Fields | None = None


class EditTicket(Args):
    ticket_id: TicketId
    fields: Fields


class AddComment(Args):
    ticket_id: TicketId
    text: Text


class LinkTickets(Args):
    ticket_id: TicketId
    other_id: TicketId


class CannotDo(Args):
    reason: Text


A = TypeVar("A", bound=Args)


def read(model: type[A], given: dict) -> A:
    """The arguments as the tool uses them, or a `ToolError` that names the first one that is wrong, and why."""
    try:
        return model.model_validate(given)
    except ValidationError as e:
        first = e.errors()[0]
        name = str(first["loc"][0]) if first["loc"] else "arguments"
        if first["type"] == "extra_forbidden":
            raise ToolError(f"unexpected argument: {name[:40]}") from None
        why = first.get("ctx", {}).get("error")
        raise ToolError(f"{name} {why if first['type'] == 'value_error' else 'must be a string'}") from None
