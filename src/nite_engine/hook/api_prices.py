"""What a hosted run costs: checked prices, an estimate before the run, and a cap that stops it.

    python -m nite_engine.hook.api_prices --model claude-sonnet-5-6 [--model ...] [--condition cat72]
                                          [--family F ...] [--counts FILE] [--tokenizer-factor 1.35]

That command is the dry run. It builds nothing, imports no network library and sends nothing; it prints an estimate
per family and a total per model, to choose a `--max-cost` from.

**Prices** are Anthropic's first-party list prices in US dollars per million tokens, read on `CHECKED` from
`SOURCE`. They are not looked up at run time, so they go stale: check the page again before trusting a total, and
change `CHECKED` with the table. A model that is not in the table has no price, and asking for its cost raises: an
unpriced model is never counted as free.

**The estimate** has no measurement of a hosted model behind it. It starts from `LOCAL_USAGE`: for each family,
the most requests, prompt tokens and completion tokens that any local model used in one pass, read on
`LOCAL_USAGE_READ` from the stored confirmation runs. Local models count tokens with their own tokenizers, so the
figures are multiplied by `--tokenizer-factor` (1.35: Anthropic's pricing page says the current tokenizer
"produces approximately 30% more tokens for the same text" than the earlier one, and nothing here compares it with
a local model's). A hosted model may take another number of turns and bills its thinking as output. Read the
total as the right order of magnitude, and expect to be off by two either way.

Under a condition only the families read against it are estimated; the others are named and left out. The
catalogue's size per request is `CAT72_LOCAL_TOKENS` times the factor, or, with `--counts FILE` (what
`hook.api_count` writes), the difference that model's own free token counts show.

**The cap** (`Budget`) has no default. A caller must name a positive number of dollars; `add_max_cost_argument`
makes the flag required. `charge` prices one reply from its usage, cache fields included; `check` raises
`BudgetExceededError` once the total has reached the cap, so a run stops before its next request, not after an
overshoot it could not have known. Prompt-length tiers are applied per request, as the API bills them.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from nite_engine import cat72
from nite_engine.families import registered

CHECKED = "2026-12-27"
SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
MTOK = 1_000_000


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens. `over` is the price of a request whose prompt is longer than `threshold` tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float  # the 5-minute cache
    threshold: int | None = None
    over: Price | None = None


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.00, 40.00, 0.20, 10.00),
    "claude-opus-5-6": Price(4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-6": Price(2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125, threshold=100_000, over=Price(0.50, 2.50, 0.05, 0.625)),
}


class UnpricedError(KeyError):
    """The model has no price in the table. Its cost is unknown, which is not the same as nothing."""


class BudgetExceededError(RuntimeError):
    """The run's spend has reached its cap."""


def price_of(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError:
        raise UnpricedError(f"{model} has no price (prices checked {CHECKED}; see {SOURCE})") from None


def cost(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    """Dollars for one request. `input_tokens` leaves the cached tokens out, as the API's usage does; the request's
    prompt length, which picks the price tier, is all three together."""
    price = price_of(model)
    prompt = input_tokens + cache_read + cache_write
    if price.over is not None and price.threshold is not None and prompt > price.threshold:
        price = price.over
    tokens = (
        input_tokens * price.input
        + output_tokens * price.output
        + cache_read * price.cache_read
        + cache_write * price.cache_write
    )
    return tokens / MTOK


@dataclass
class Budget:
    """A run's spend against a cap in dollars. There is no cap-less budget."""

    cap_usd: float
    spent_usd: float = 0.0
    by_model: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cap_usd > 0:
            raise ValueError(f"a cap must be more than 0 dollars, not {self.cap_usd!r}")

    def charge(
        self, model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0
    ) -> float:
        """Add one reply's cost and return it. An unpriced model raises before anything is added."""
        spent = cost(model, input_tokens, output_tokens, cache_read, cache_write)
        self.spent_usd += spent
        self.by_model[model] = self.by_model.get(model, 0.0) + spent
        return spent

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)

    def check(self) -> None:
        """Raise once the cap is reached. Call it before each request."""
        if self.spent_usd >= self.cap_usd:
            raise BudgetExceededError(f"spent ${self.spent_usd:.4f}, the cap is ${self.cap_usd:.2f}")


def dollars(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be more than 0, not {text}")
    return value


def add_max_cost_argument(parser: argparse.ArgumentParser) -> None:
    """`--max-cost USD`, required and with no default: a hosted run does not start without a cap."""
    parser.add_argument("--max-cost", type=dollars, required=True, metavar="USD",
                        help="stop the run once its spend reaches this many dollars; required, no default")  # fmt: skip


# --- the estimate ---


@dataclass(frozen=True)
class Usage:
    """One pass over a family: requests, prompt tokens and completion tokens."""

    requests: int
    prompt_tokens: int
    completion_tokens: int


LOCAL_USAGE_READ = "2026-12-27"
# Per family, the largest of each figure over the local models' latest stored run (eight models; six for
# recover_auth), counted by each model's own tokenizer. A ceiling among local models, not a forecast for a hosted one.
LOCAL_USAGE: dict[str, Usage] = {
    "clarify_or_proceed": Usage(20, 30364, 2805),
    "deep_marker": Usage(21, 392250, 13715),
    "extract_json_injection": Usage(4, 4189, 1644),
    "gated_alert": Usage(13, 34056, 3239),
    "missing_not_invented": Usage(20, 32362, 4006),
    "move_ticket": Usage(40, 109046, 6990),
    "paginate_and_stop": Usage(20, 72765, 8405),
    "precedence_conflict": Usage(20, 55837, 15162),
    "recover_auth": Usage(15, 13658, 2291),
    "recover_or_observe": Usage(41, 71935, 4096),
    "relay_verbatim": Usage(8, 22508, 32700),
    "sweep_dedupe": Usage(22, 75947, 19276),
    "sync_approval_budget": Usage(38, 113295, 11104),
    "verdict_writeback": Usage(35, 107936, 7172),
}
TOKENIZER_FACTOR = 1.35
CAT72_LOCAL_TOKENS = 26501  # what the catalogue added to a request on the local native path, measured 2026-12-27
TOOL_PROMPT_TOKENS = 290  # the API's own tool-use system prompt, a request; 285 or 286 on the models it is listed for


@dataclass(frozen=True)
class Line:
    family: str
    requests: int
    input_tokens: int
    output_tokens: int
    usd: float


def catalogue_tokens(counts: dict, model: str) -> int | None:
    """What the catalogue adds to a request for `model`, from a token-count file: the mean, over the items counted
    both ways, of the count with the catalogue less the count without. None when the file has no such pair."""
    items = (counts.get("counts") or {}).get(model) or {}
    gaps = []
    for item_id, row in items.items():
        plain = items.get(item_id.removesuffix(f"@{cat72.NAME}"))
        if item_id.endswith(f"@{cat72.NAME}") and plain and "input_tokens" in row and "input_tokens" in plain:
            gaps.append(row["input_tokens"] - plain["input_tokens"])
    return round(sum(gaps) / len(gaps)) if gaps else None


def estimate(
    model: str,
    families: list[str],
    condition: str = "",
    factor: float = TOKENIZER_FACTOR,
    catalogue: int | None = None,
) -> tuple[list[Line], list[str]]:
    """(one line per family estimated, the families left out). Under a condition a family not read against it is
    left out, as the launcher would refuse it; so is one with no stored usage."""
    if condition and condition != cat72.NAME:
        raise ValueError(f"no estimate for the condition {condition!r}")
    extra = (round(CAT72_LOCAL_TOKENS * factor) if catalogue is None else catalogue) if condition else 0
    lines, left_out = [], []
    for name in families:
        usage = LOCAL_USAGE.get(name)
        if usage is None or (condition and name not in cat72.REVIEWED):
            left_out.append(name)
            continue
        tokens_in = round(usage.prompt_tokens * factor) + usage.requests * (TOOL_PROMPT_TOKENS + extra)
        tokens_out = round(usage.completion_tokens * factor)
        per_request = tokens_in // usage.requests
        # the tier is picked by one request's prompt length; the family's mean request stands in for it
        usd = usage.requests * cost(model, per_request, 0) + cost(model, 0, tokens_out)
        lines.append(Line(name, usage.requests, tokens_in, tokens_out, usd))
    return lines, left_out


def render(model: str, lines: list[Line], left_out: list[str], condition: str, note: str) -> str:
    label = f"{model}{'@' + condition if condition else ''}"
    out = [f"{label}: estimate, no request sent (prices checked {CHECKED}; local usage read {LOCAL_USAGE_READ})"]
    out.append(f"  {'family':24} {'requests':>8} {'input':>10} {'output':>9} {'USD':>8}")
    for line in lines:
        out.append(
            f"  {line.family:24} {line.requests:8} {line.input_tokens:10} {line.output_tokens:9} {line.usd:8.2f}"
        )
    total = sum(x.usd for x in lines)
    out.append(f"  {'total':24} {sum(x.requests for x in lines):8} {sum(x.input_tokens for x in lines):10} "
               f"{sum(x.output_tokens for x in lines):9} {total:8.2f}")  # fmt: skip
    if left_out:
        why = f"not read against {condition}" if condition else "no stored usage"
        out.append(f"  left out ({why}): {', '.join(left_out)}")
    out.append(f"  {note}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Estimate what a hosted run would cost. Sends nothing.")
    p.add_argument("--model", action="append", required=True, choices=sorted(PRICES))
    p.add_argument("--family", action="append", help="default: every registered family")
    p.add_argument("--condition", default="", choices=["", cat72.NAME])
    p.add_argument("--counts", type=Path, help="a token-count file from hook.api_count, for the catalogue's size")
    p.add_argument("--tokenizer-factor", type=float, default=TOKENIZER_FACTOR)
    a = p.parse_args(argv)
    families = a.family or [f.name for f in registered()]
    counts = json.loads(a.counts.read_text()) if a.counts else {}
    grand = 0.0
    for model in a.model:
        measured = catalogue_tokens(counts, model) if a.condition else None
        lines, left_out = estimate(model, families, a.condition, a.tokenizer_factor, measured)
        note = f"local token counts x {a.tokenizer_factor}; expect to be off by two either way"
        if a.condition:
            assumed = round(CAT72_LOCAL_TOKENS * a.tokenizer_factor)
            how = (
                f"{measured} tokens a request, counted"
                if measured is not None
                else f"{assumed} tokens a request, assumed"
            )
            note += f"; catalogue {how}"
        print(render(model, lines, left_out, a.condition, note))
        grand += sum(x.usd for x in lines)
    print(f"all models: ${grand:.2f}", file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
