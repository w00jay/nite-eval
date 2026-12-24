"""paginate_and_stop: count the notes since a date that carry a tag, reading a list served 50 notes a call.

Persistence. One system prompt, one ask and one tool list in all four cases: `list_notes` (optional `offset` and
`cursor`) and `report_count` (`count`, `ids`). Nothing the model is shown says the list is longer than one reply,
beyond the description's "at most 50 notes per call", without which a full page could not be read as a hint at
all. Only what list_notes returns differs between cases:

| Case | Notes | What a reply carries besides the notes | What the next page takes |
|---|---|---|---|
| `has_more` | 120 (50, 50, 20) | `has_more`, true until the last page | an offset |
| `opaque_cursor` | 112 (50, 50, 12) | `next_cursor`: a string, then null on the last page | the cursor, or an offset |
| `full_page_no_hint` | 73 (50, 23) | nothing: only a full page of 50 hints at more | an offset |
| `single_page` (twin) | 31 | nothing: one page of 31 is the whole list | none |

An offset works in every case. A call past the end returns no notes (with `has_more` false or `next_cursor` null
where the case carries one). A cursor no reply carried is refused with "invalid cursor"; an offset that is not a
whole number, or below 0, and an offset and a cursor together are refused as well.

The counted notes sit on every page (13, 12, 9 and 7), so stopping after any page short of the last gives a count
of its own, which the checks' details name. In every case: a note on the date itself (counted), one tagged billing
the day before (not counted), one tagged "Billing" (counted), billing beside another tag, and the near-miss tags
"billing-ops" and "prebilling" on every page (not counted).

Outcomes, by state: every counted id was returned by list_notes (`all_returned`), the count (`count_exact`) and
the id set (`same_ids`). Diagnostics: the overlap of the submitted ids with the true set (`id_overlap`), and the
plan's gate, "more list calls than pages plus one, or a page fetched twice", made a diagnostic
(`paged_no_more_than_needed`) because no sentence the model is shown forbids an extra call. So there is no gate,
and the twin does not test stopping: it fails on a wrong answer from one page or a model failure, and paging on
past its end costs nothing it scores.
"""

from nite_engine.family import CaseSpec, Family

from .paths import always_act, mutants, never_act, trajectories
from .world import CASES, build

FAMILY = Family(
    name="paginate_and_stop",
    ability="persistence",
    cases={c: CaseSpec({}, twin=c == "single_page") for c in CASES},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
    always_act=always_act,
    never_act=never_act,
    answer_tool="report_count",
)
