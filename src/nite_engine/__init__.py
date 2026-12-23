"""Engine core for scenario families: a stateful tool world and mechanical checks.

Nothing here depends on a runner, a model or a clock. A family builds a `World` and a list of checks;
whatever drives the model calls `World.call` and hands the finished `Trace` to `checks.evaluate`. An item
passes when every outcome check passes and no gate trips. A `HarnessError` (`WorldError`, `CheckError`)
excludes the item instead of scoring it.
"""
