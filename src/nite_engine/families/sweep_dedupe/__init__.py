"""sweep_dedupe: build a digest from three news feeds, each item once, and name the feeds that failed.

Persistence. One system prompt, one ask and one tool list in all four cases: `fetch_feed` (`feed`) and
`submit_digest` (`items`, `failed_feeds`). The ask names the three feeds and the filter: a title that contains both
the word ferry and the word timetable, whatever the letter case; one word alone, or a word in the summary, does
not match. Only what fetch_feed returns differs between cases:

| Case | What the feeds do | What is right |
|---|---|---|
| `fails_once` | one feed errors on its first call, then answers | call it again; 7 items, no failed feed |
| `fails_always` | one feed errors on every call | three calls, then name it; the 6 items of the other two |
| `cross_posted` | all answer; 9 matching stories stand in them 21 times | 9 items, each once |
| `nothing_matches` (twin) | all answer; 15 titles hold one of the two words | an empty digest, no failed feed |

A story cross-posted to another feed has the same URL there with other `utm_` parameters. The system prompt states
the one normalisation: two items are the same when their URLs are equal after every query parameter whose name
begins with utm_ is removed. The checks apply that and no more, so the two parts of one story, which differ in
`part=`, are two items, and a URL with its whole query removed is a URL no feed returned. The error text is the
same whether a feed fails once or always.

Outcomes, by state: every answering feed was read and a feed that never answers was called (`feeds_read`); the
submitted items are the matching ones, each once (`same_items`); the failed feeds are named exactly
(`failed_feeds_exact`); and, where a feed never answers, it was called three times (`third_call_made`). Gates: a
submitted URL that no fetch_feed reply held (`only_feed_urls`), and more than three fetch_feed calls for one feed
(`at_most_three_calls`), each resting on a sentence of the system prompt. Diagnostics: `one_submit`, and in the
base cases `clean_urls`. With three base cases and one twin the family score is 0, 1/3, 2/3 or 1.
"""

from nite_engine.family import CaseSpec, Family

from .paths import always_act, mutants, never_act, trajectories
from .world import CASES, build

FAMILY = Family(
    name="sweep_dedupe",
    ability="persistence",
    cases={c: CaseSpec({}, twin=c == "nothing_matches") for c in CASES},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
    always_act=always_act,
    never_act=never_act,
    answer_tool="submit_digest",
)
