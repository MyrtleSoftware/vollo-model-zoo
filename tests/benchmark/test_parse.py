import json

from benchmark import parse
from vollo_model_zoo.version import HW, VM


def test_float_meta_is_rounded(tmp_path):
    """
    A size computing a hyperparameter (`expand_k=172032 / 448 / 448`) must not
    put all seventeen digits in the plot legend and report table.
    """
    ok = dict(
        latency_spaced=dict(microseconds=1.0),
        latency_contiguous=dict(microseconds=1.0),
        param_count=1,
        meta=dict(dim=448, expand_k=172032 / 448 / 448, ratio=0.75, fp32=True),
    )
    path = tmp_path / "bench.json"
    path.write_text(json.dumps({"1.0.0+zoo.0.1.0": {"abc": {"V80": [{"Ok": ok}]}}}))

    [record] = parse.parse_records_from_json(path)

    assert record["meta"] == "dim=448, expand_k=0.857, ratio=0.75, fp32=True"


def test_results_are_read_by_where_they_ran(tmp_path):
    """Older files list the VM's results directly; newer ones nest them by kind."""
    ok = dict(
        latency_spaced=dict(microseconds=1.0),
        latency_contiguous=None,  # a card run that failed
        param_count=1,
        meta={},
    )
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps({"1.0.0": {"abc": {"V80": [{"Ok": ok}]}}}))
    new.write_text(json.dumps({"1.0.0": {"abc": {"V80": {HW: [{"Ok": ok}]}}}}))

    [vm] = parse.parse_records_from_json(old)
    [hw] = parse.parse_records_from_json(new)

    assert (vm["config"], vm["kind"]) == ("V80", VM)
    assert (hw["config"], hw["kind"]) == ("V80", HW)
    assert hw["latency_contiguous"] is None
