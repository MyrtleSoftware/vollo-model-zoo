import json
import sys
from pathlib import Path

import pytest

from benchmark import site
from vollo_model_zoo.version import HW, VM


def _record(
    version: str, meta: str, latency: float | None, kind: str = VM, config="V80"
) -> dict:
    return dict(
        version=version,
        model="model",
        config=config,
        kind=kind,
        latency_spaced=latency,
        latency_contiguous=latency,
        param_count=1000,
        meta=meta,
    )


def _ok(latency: float | None) -> dict:
    us = None if latency is None else {"microseconds": latency}
    return {"Ok": dict(param_count=1000, latency_spaced=us, latency_contiguous=us)}


def _build(tmp_path, monkeypatch, data: dict) -> dict:
    """
    Build the site from one benchmark file holding `data`, and return its
    `data.json`.
    """
    file = tmp_path / "vollo_30.2.1+zoo.0.9.2.json"
    file.write_text(json.dumps(data))
    out = tmp_path / "site"
    monkeypatch.setattr(sys, "argv", ["site", str(file), "--output", str(out)])

    assert site.main() == 0

    return json.loads((out / "data.json").read_text())


def test_versions_stay_in_order_when_a_size_starts_later():
    """
    A size first measured in a later version (a renamed or new size) may come
    first in the records; the versions must still run oldest to newest, with
    each size's points at the versions it was measured in.
    """
    old = ["29.0.0+zoo.0.6.0", "29.1.0+zoo.0.6.0", "30.1.0+zoo.0.6.0"]
    new = "30.1.0+zoo.0.10.0"
    records = [_record(new, "dim=384", 1.1)]
    records += [_record(v, "dim=400", 1.0) for v in reversed(old)]

    data = site.site_data(records)

    assert data["versions"] == old + [new]
    series = {s["meta"]: s["version"] for s in data["models"]["model"]["V80"]}
    assert series == {"dim=384": [new], "dim=400": old}


def test_site_serves_the_locked_plotly_js(tmp_path, monkeypatch):
    """
    The page loads `plotly.min.js` from beside it, so the build must copy in
    the one the locked plotly package ships.
    """
    data = max((Path(__file__).parents[2] / "benchmark/data").glob("*.json"))
    monkeypatch.setattr(sys, "argv", ["site", str(data), "--output", str(tmp_path)])

    assert site.main() == 0

    served = (tmp_path / "plotly.min.js").read_bytes()
    assert served == site._PLOTLY_JS.read_bytes()
    assert b'src="plotly.min.js"' in (tmp_path / "index.html").read_bytes()


def test_vm_and_card_results_are_kept_apart():
    """
    Each kind gets its own versions and configs: a card is measured in fewer
    of either than the VM.
    """
    records = [
        _record("30.1.1+zoo.0.9.2", "", 1.0),
        _record("30.2.1+zoo.0.9.2", "", 1.0),
        _record("30.2.1+zoo.0.9.2", "", 2.0, kind=HW, config="IA-840f"),
    ]

    data = site.kinds_data(records)

    assert data[VM]["versions"] == ["30.1.1+zoo.0.9.2", "30.2.1+zoo.0.9.2"]
    assert data[HW]["versions"] == ["30.2.1+zoo.0.9.2"]
    assert list(data[VM]["models"]["model"]) == ["V80"]
    assert list(data[HW]["models"]["model"]) == ["IA-840f"]


def test_a_card_latency_it_couldnt_run_stays_null(tmp_path, monkeypatch):
    """
    A size the card couldn't run has a null latency, which the page leaves
    as a gap; it must not stop the build or turn into a number.
    """
    v = "30.2.1+zoo.0.9.2"
    data = _build(
        tmp_path,
        monkeypatch,
        {v: {"model": {"V80": {VM: [_ok(1.0)], HW: [_ok(None)]}}}},
    )

    assert data[HW]["models"]["model"]["V80"][0]["spaced"] == [None]
    assert data[VM]["models"]["model"]["V80"][0]["spaced"] == [1.0]


@pytest.mark.parametrize("kind", [VM, HW])
def test_the_site_builds_with_one_kind_alone(tmp_path, monkeypatch, kind):
    """
    Every file before the cards has the VM's results alone, and a card run
    may come without them; the missing kind is null, which the page disables.
    """
    v = "30.2.1+zoo.0.9.2"
    data = _build(tmp_path, monkeypatch, {v: {"model": {"V80": {kind: [_ok(1.0)]}}}})

    other = HW if kind == VM else VM
    assert data[other] is None
    assert data[kind]["versions"] == [v]


def test_an_old_file_counts_as_the_vm(tmp_path, monkeypatch):
    """
    Files before the cards list a config's results directly.
    """
    v = "30.1.0+zoo.0.6.0"
    data = _build(tmp_path, monkeypatch, {v: {"model": {"V80": [_ok(1.0)]}}})

    assert data[VM]["versions"] == [v]
    assert data[HW] is None
