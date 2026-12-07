import sys
from pathlib import Path

from benchmark import site


def _record(version: str, meta: str, latency: float) -> dict:
    return dict(
        version=version,
        model="model",
        config="V80",
        latency_spaced=latency,
        latency_contiguous=latency,
        param_count=1000,
        meta=meta,
    )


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
