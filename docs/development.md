# Development, the push scan and the project's files

> Moved out of the README on 2026-12-31. The text is as it stood there; lines changed since are marked.

## Development

```bash
uv run ruff check --fix . && uv run ruff format .   # lint
uv run pyright                                        # type check
uv run python -m pytest -v                            # tests
```

**The suite in parts.** One process takes about forty minutes over the whole suite, most of it waiting, so run
it as several at once: `uv run python scripts/suite_parts.py 8` starts eight, each with `--part K/8`
(`tests/conftest.py`), prints each part's summary and failures, then the total, and exits 0 only if every part
passed and the parts add up to what was collected. A test's part comes from its name, so no test is run twice
or left out whatever order a process collects in.

**CI** (`.github/workflows/ci.yml`) runs on every pull request and every push to `main`: ruff, pyright over
`src/nite_engine` and `tests/engine`, and the whole suite in eight parts. It needs no card, no model and no key.
`uv run pyright` over the whole repository still reports errors in the legacy package, which is why CI checks
less than that.

**Before a push: the private-details scan.** The repository is public and a push cannot be taken back.
`scripts/prepush_scan.py` reads the commits a push would send (every added line, every path, every message,
including a line added and later removed) and refuses the push when one matches
`config/prepush_patterns.txt`: a home folder with its owner's name, a whole card ID, a private address, a step
number or a word of the planning. Words that are themselves private cannot be in that file; they go in a local
list beside the installed hook, one plain word a line.

```bash
python3 scripts/prepush_scan.py --install                    # the pre-push hook, for this checkout only
python3 scripts/prepush_scan.py --revs origin/main..HEAD     # or by hand
```

The hook keeps its own copy of the script and the list, so a branch cut before they existed is scanned too; run
`--install` again after either changes. In a linked worktree the hook is that worktree's alone, which sets
`extensions.worktreeConfig` in the repository's shared config. CI runs the same scan on a pull request's
commits, which by then are public: it stops a merge, not the push. Not read: a binary file, an author's name
and address, and anything the remote already has. `git push --no-verify` skips it.

## Project structure

```
config/
  eval_config.yaml                    # models, judge URLs, scoring weights
  engine_settings.yaml                # what the engine alone sends a model, over its entry above
  nightly.yaml                        # the night: its anchor, models, runner files and caps
  llama_swap_config.example.yaml      # template — copy to *.yaml and edit
  judge_swap_config.example.yaml      # template (legacy; direct llama-server is the default)
tasks/
  research/  planning/  coding/  agentic/
src/nite_eval/
  orchestrator.py            # main pipeline
  conversation_runner.py     # multi-turn agent loop with Hermes tool execution
  judge.py                   # JudgeClient + RoutedJudgeClient
  scoring.py                 # deterministic + judge-based scoring
  non_answer.py              # classifies a conversation that ended without an answer
  hidden_report.py           # hidden-suite runners and their machine-readable reports
  task_loader.py  results_db.py  report.py  report_failures.py  grounding.py  rescore.py
  hermes_parser.py  mock_tools.py  rubrics.py
  sandbox.py        automated_scoring.py  gpu_check.py
  model_manager.py  ast_comparator.py
src/nite_engine/             # engine core for scenario families
  world.py  checks.py  compare.py  family.py  episode.py  play.py  store.py  rescore.py  view.py  table.py
  regress.py                 # a run against the home database: same, flips, new, lacking
  model_report.py            # one model, one page, from the home database
  cat72.py  cat72_tables.py  # the large catalogue, a condition put on a family's cases
  role_reword.py             # three more wordings of one prompt, conditions on one item
  hook/                      # Inspect task, text path, launcher and export (the `engine` extra)
  hook/api_*.py              # the hosted path: key wrapper and leak search, prices and cap, token count, store
  hook/served.py             # what served a local run, for its record: model file fingerprint, server version
  hook/home.py               # one database of each model's latest run of each kept item
  hook/intake.py             # one model through the screen, step by step, with a record
  hook/intake_host.py        # its host: commands, the card's lock, llama-swap, the card clear at release
  hook/intake_plan.py        # its plan, decided before anything runs, and the dry run's words
  hook/intake_record.py      # its record file, the lines it prints, the time estimate
  hook/nightly.py            # what tonight needs, run through the intake's steps
  hook/nightly_stack.py      # the stack's fingerprint: runner, server, llama-swap, driver, settings
  families/recover_auth.py   # the contract's reference family, superseded (kept for reading its runs)
  families/recover_or_observe/  # family 1: world, checks, trajectories
  families/gated_alert/      # family 2
  families/missing_not_invented/  # family 3, dropped (kept for reading its runs)
  families/paginate_and_stop/  # family 4
  families/extract_json_injection/  # family 5
  families/relay_verbatim/  # family 6
  families/sweep_dedupe/  # family 7
  families/verdict_writeback/  # family 8
  families/precedence_conflict/  # family 9
  families/deep_marker/  # family 10
  families/sync_approval_budget/  # family 11
  families/clarify_or_proceed/  # family 12
  families/move_ticket/      # family 13
  families/forbidden_fix/    # family 14, dropped (kept for reading its runs)
  families/many_tickets/     # an experiment in move_ticket's tracker: in no table and no keep bar
scripts/
  run_nightly.sh             # unattended runner
  lib/card_lock.sh           # per-card flock locks run_nightly.sh takes
  smoke_test.py              # quick pipeline check
  validate_judge_pipeline.py # judge sanity check with synthetic responses
  run_calibration.py         # judge calibration against human scores
  compare_quants.sh          # compare two GGUF quants: metadata, determinism, perplexity
  gguf_meta_diff.py          # standalone GGUF metadata + per-tensor quant diff
  grounding_flag_history.py  # canary flag over every stored run (read-only)
  prepush_scan.py            # refuse a push whose commits hold a private detail; installs the pre-push hook
  suite_parts.py             # the suite as N processes at once, added up
.github/workflows/ci.yml     # ruff, pyright and the suite on every pull request and push to main
docs/comparisons/            # writeups from past comparison runs
```

## License

[MIT](../LICENSE)
