"""The runner hook: a family run as an Inspect task. The only part of `nite_engine` that imports Inspect or
`nite_eval`; it needs the optional extra `engine`, and nothing outside this package imports it.

- `task.py`: the task, the loop over a case's world, the wall-time limit and the scorer.
- `native_path.py`: the model API for models whose calls the server parses, Inspect's own with schemas sent whole.
- `text_path.py`: the model API for models that write their tool calls as text, parsed by the legacy parser.
- `launch.py`: builds the model with the house request settings and runs a family, always logging every
  model call in full.
"""
