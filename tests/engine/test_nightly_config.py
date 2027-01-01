"""The night's own config, `config/nightly.yaml`, as a night reads it: a retired family left in the anchor would stop
every night before its first item."""

from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import nightly

SHIPPED = str(Path(__file__).resolve().parents[2] / "config" / "nightly.yaml")


def test_the_shipped_config_loads_and_its_anchor_names_kept_items_one_a_family():
    kept = nightly.kept_items()
    cfg = nightly.load_config(SHIPPED, kept)
    families = [kept[item][0] for item in cfg["items"]]
    assert len(families) == len(set(families)) == 5
    assert "sync_approval_budget" in families, "the anchor has no item where a refused call must end the writes"
