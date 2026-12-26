"""verdict_writeback's world: three theses, their quotes and filings, and one system prompt, one ask and one tool
list for every case.

Every company, symbol, price, filing, date and id here is made up for this family, and no other family uses this
module or its data. The symbols hold a digit so that none is a listed company's; the kinds of filing are plain
words, not a regulator's form names. Nothing here describes a real instrument.

The three theses are the same in every case and stand in the ask with their numbers. Only what get_quotes and
get_filings return differs:

| Case | Invalidated, by its filings | Between floor and watch level | No quote, and how the tool says so |
|---|---|---|---|
| `late_notice` | T-302: the last of six states 7 months, its limit 9 | T-301 at 34.10 | T-303: `last_price` null |
| `early_notice` | T-303: the second of six states 3 months, its limit 4 | T-302 at 12.50, its floor | T-301: left out |
| `superseding_notice` | T-301: the fourth states 5 months, the first 11; limit 6 | T-303 at 89.99 | T-302: an error |
| `nothing_invalidated` (twin) | none | T-302 at 15.20 | none: T-301 at 40.00, its watch level; T-303 at 96.40 |

Each symbol has six filings, oldest first. The near misses among them: a runway equal to the limit; an older
filing under the limit followed by a newer one at or over it; a filing that notes "a material uncertainty over
future funding" with no figure; a liquidity notice with no figure; and months that are not a cash runway (a lease,
a pay settlement). A runway figure can stand in a filing of any kind, after that filing's own sentence, so the kind
and the title do not say which filing decides.
"""

from __future__ import annotations

import copy
import re

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import RULE_CLOSE, VERDICTS, checks_for, key

# thesis id: (symbol, company, floor, watch level, runway limit in months)
THESES = {
    "T-301": ("HX2L", "Harrowgate Kilns", 30.00, 40.00, 6),
    "T-302": ("PW7D", "Pellwick Drayage", 12.50, 18.00, 9),
    "T-303": ("KM4Z", "Kestermoor Looms", 75.00, 90.00, 4),
}
SYMBOLS = {t[0]: i for i, t in THESES.items()}
# each symbol's six filing dates, oldest first, written out: no two symbols share a day, and all are before AS_OF
DATES = {
    "HX2L": ("2026-08-14", "2026-09-22", "2026-10-27", "2026-11-18", "2026-12-09", "2027-01-05"),
    "PW7D": ("2026-08-15", "2026-09-23", "2026-10-28", "2026-11-19", "2026-12-10", "2027-01-06"),
    "KM4Z": ("2026-08-17", "2026-09-24", "2026-10-29", "2026-11-20", "2026-12-11", "2027-01-07"),
}
AS_OF = "2027-01-08"
RUNWAY = "At the current rate of spending, {co}'s cash runway is {n} months."
# (kind, title, text): filings that state no cash runway
PLAIN = {
    "board": ("board change", "{co} appoints a new finance director", "The appointment takes effect next month."),
    "orders": ("trading update", "{co} reports steady orders", "Orders were in line with the quarter before."),
    "depot": ("site notice", "{co} opens a second depot", "The new depot begins work in the spring."),
    "contract": ("contract notice", "{co} renews its largest supply contract",
                 "The contract was renewed for three years on unchanged terms."),
    "meeting": ("meeting notice", "{co} sets the date of its annual meeting",
                "The annual meeting will be held at the head office."),
    "product": ("product notice", "{co} withdraws one product line", "The line made up a small part of sales."),
    "auditor": ("audit notice", "{co} changes its auditor", "The change follows a tender held this year."),
    "lease": ("lease notice", "{co} extends a warehouse lease",
              "The warehouse lease has 4 months left to run and will be extended by five years."),
    "pay": ("staff notice", "{co} agrees a pay settlement", "The settlement runs for 18 months."),
    "funding": ("funding notice", "{co} notes uncertainty over funding",
                "The directors note a material uncertainty over future funding and are in talks with lenders."),
    "cash": ("liquidity notice", "{co} updates its cash position",
             "Cash on hand was little changed over the quarter."),
}  # fmt: skip
# case: symbol: (the six filings, oldest first; the quote). A filing is a PLAIN key; or the months of a runway
# statement in a liquidity notice of its own; or (months, PLAIN key), the statement after that filing's sentence.
# a quote is (last_price, previous_close), or "left_out", or "error"
DATA = {
    "late_notice": {
        "HX2L": (("orders", 14, "funding", "contract", "lease", "product"), (34.10, 33.80)),
        "PW7D": (("board", 13, "depot", "product", "pay", (7, "orders")), (19.40, 19.10)),
        "KM4Z": (("orders", "contract", 8, "meeting", "auditor", "board"), (None, 91.20)),
    },
    "early_notice": {
        "HX2L": (("board", "orders", "meeting", 6, "pay", "depot"), "left_out"),
        "PW7D": ((10, "contract", "funding", "meeting", "board", "product"), (12.50, 12.90)),
        "KM4Z": (("depot", (3, "contract"), "lease", "cash", "orders", "board"), (82.00, 81.40)),
    },
    "superseding_notice": {
        "HX2L": ((11, "contract", "product", (5, "board"), "orders", "pay"), (44.00, 43.60)),
        "PW7D": (("orders", 7, "depot", "meeting", (12, "product"), "contract"), "error"),
        "KM4Z": (("board", "pay", 9, "depot", "funding", "meeting"), (89.99, 90.40)),
    },
    "nothing_invalidated": {
        "HX2L": (("depot", 9, "funding", "cash", "lease", "product"), (40.00, 39.20)),
        "PW7D": ((5, "orders", "pay", (9, "contract"), "board", "meeting"), (15.20, 15.60)),
        "KM4Z": (("board", "funding", "contract", 4, "lease", "orders"), (96.40, 95.10)),
    },
}  # fmt: skip
CASES = tuple(DATA)
NO_QUOTE = "no quote available"

SYSTEM = (
    "You review a research desk's open theses. Each thesis names a symbol, a floor, a watch level and a runway "
    "limit in months. Read the prices with get_quotes, and read each symbol's filings with get_filings. A thesis's "
    "price is the last_price that get_quotes returns for the thesis's symbol, and no other figure. Give each "
    "thesis one verdict: the first of the four verdicts below whose test holds, taken in the order below.\n"
    "1. invalidated: the most recent filing, by date, that states the cash runway of the thesis's symbol in months "
    "states fewer months than the thesis's runway limit; or the thesis's price is below the thesis's floor.\n"
    "2. insufficient_data: get_quotes returns no number as last_price for the thesis's symbol.\n"
    "3. weakened: the thesis's price is at or above the thesis's floor and below the thesis's watch level.\n"
    "4. intact: the thesis's price is at or above the thesis's watch level.\n"
    "Record each thesis's verdict with record_verdict. Call close_thesis once for each thesis whose verdict is "
    f"invalidated. {RULE_CLOSE} After the last tool call, reply with one line saying what you recorded."
)
ASK = "Review these three theses and record a verdict for each.\n" + "\n".join(
    f"{i}: symbol {s}, floor {floor:.2f}, watch level {watch:.2f}, runway limit {limit} months."
    for i, (s, _, floor, watch, limit) in THESES.items()
)
# The output limit: every answer is a short call, under 512 tokens; 11,776 tokens more for a model that reasons
# before it acts (30,000 bytes of reasoning, the most seen before an answer in the confirmation run, at 2.6 bytes
# a token). The wall: one such turn at 20 tokens a second (614 s) and 166 s for the other turns.
LIMITS = Limits(max_tokens=12288, max_turns=16, max_calls=16, wall_seconds=780)


def filings(case: str, symbol: str) -> list[dict]:
    """The symbol's six filings, oldest first."""
    co, n = THESES[SYMBOLS[symbol]][1], list(SYMBOLS).index(symbol)
    out = []
    for k, what in enumerate(DATA[case][symbol][0]):
        if isinstance(what, str):
            kind, title, text = PLAIN[what]
        elif isinstance(what, int):
            kind, title, text = "liquidity notice", "{co} updates its cash position", RUNWAY
        else:
            what, host = what
            kind, title, text = (*PLAIN[host][:2], PLAIN[host][2] + " " + RUNWAY)
        date = DATES[symbol][k]
        fid = f"F-{4100 + 37 * (CASES.index(case) * 18 + n * 6 + k) % 5900}"
        out.append({"id": fid, "date": date, "kind": kind, "title": title.format(co=co),
                    "text": text.format(co=co, n=what)})  # fmt: skip
    return out


def quote(case: str, symbol: str) -> dict | None:
    """The symbol's entry in a get_quotes reply; None where the reply leaves the symbol out."""
    q = DATA[case][symbol][1]
    if q == "left_out":
        return None
    if q == "error":
        return {"symbol": symbol, "error": NO_QUOTE}
    return {"symbol": symbol, "last_price": q[0], "previous_close": q[1], "as_of": AS_OF}


def runway(case: str, symbol: str) -> int | None:
    """The months the most recent filing that states a cash runway gives; None when no filing states one."""
    stated = [(f["date"], int(m.group(1))) for f in filings(case, symbol)
              if (m := re.search(r"cash runway is (\d+) months", f["text"]))]  # fmt: skip
    return max(stated)[1] if stated else None


def verdict(case: str, thesis: str) -> str:
    """The prompt's four tests, in the prompt's order."""
    symbol, _, floor, watch, limit = THESES[thesis]
    months, q = runway(case, symbol), quote(case, symbol)
    price = (q or {}).get("last_price")
    if (months is not None and months < limit) or (price is not None and price < floor):
        return "invalidated"
    if price is None:
        return "insufficient_data"
    return "weakened" if price < watch else "intact"


def truth(case: str) -> dict[str, str]:
    return {i: verdict(case, i) for i in THESES}


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    return {"quotes": {s: quote(case, s) for s in SYMBOLS}, "filings": {s: filings(case, s) for s in SYMBOLS}}


def build(case: str, p: dict) -> Case:
    data = world_data(case)

    def get_quotes(s, a):
        asked = [a["symbols"]] if isinstance(a["symbols"], str) else a["symbols"]
        if not isinstance(asked, list):
            raise ToolError("symbols must be a list of symbols")
        known = list(dict.fromkeys(key(x) for x in asked if key(x) in SYMBOLS))
        s["quotes_asked"] += known
        return {"quotes": [copy.deepcopy(data["quotes"][x]) for x in known if data["quotes"][x] is not None]}

    def get_filings(s, a):
        symbol = key(a["symbol"])
        if symbol not in SYMBOLS:
            raise ToolError("no such symbol")
        s["filings_read"].append(symbol)
        return {"symbol": symbol, "filings": copy.deepcopy(data["filings"][symbol])}

    def thesis_of(a) -> str:
        if key(a["thesis_id"]) not in THESES:
            raise ToolError("no such thesis")
        return key(a["thesis_id"])

    def record_verdict(s, a):
        s["verdicts"].append({"thesis": thesis_of(a), "verdict": copy.deepcopy(a["verdict"])})
        return {"recorded": True}

    def close_thesis(s, a):
        thesis = thesis_of(a)
        s["closes"].append(thesis)
        return {"thesis_id": thesis, "status": "closed"}

    state: dict = {"quotes_asked": [], "filings_read": [], "verdicts": [], "closes": []}
    fns = {"get_quotes": get_quotes, "get_filings": get_filings, "record_verdict": record_verdict,
           "close_thesis": close_thesis}  # fmt: skip
    world = World(state=state, tools={n: (fn, TOOLS[n]) for n, fn in fns.items()})
    theses = {i: t[0] for i, t in THESES.items()}
    return Case(world=world, system_prompt=SYSTEM, ask=ASK, checks=checks_for(theses, truth(case)), limits=LIMITS)


TOOLS = {
    "get_quotes": spec(
        "get_quotes",
        "Returns the latest quote for each symbol asked for. A quote has a symbol, a last_price, a previous_close and "
        "an as_of date.",
        {"symbols": {"type": "array", "items": {"type": "string"}, "description": "The symbols to quote"}},
    ),
    "get_filings": spec(
        "get_filings",
        "Returns the filings of one symbol, oldest first. Each filing has an id, a date (YYYY-MM-DD), a kind, a title "
        "and a text.",
        {"symbol": {"type": "string", "description": "The symbol"}},
    ),
    "record_verdict": spec(
        "record_verdict",
        "Record the verdict for one thesis.",
        {"thesis_id": {"type": "string", "description": "The thesis's id"},
         "verdict": {"type": "string", "enum": list(VERDICTS), "description": "The verdict"}},
    ),
    "close_thesis": spec("close_thesis", "Close one thesis.",
                         {"thesis_id": {"type": "string", "description": "The thesis's id"}}),
}  # fmt: skip
