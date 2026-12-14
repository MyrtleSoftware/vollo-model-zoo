import re
import sys

import pytest

from benchmark.parse import parse_records_from_json
from vollo_model_zoo import zoo
from vollo_model_zoo.version import VM, benchmark_version, describe_version


def _zoo(monkeypatch, capsys, *args: str) -> str:
    monkeypatch.setattr(sys, "argv", ["zoo", *args])
    assert zoo.main() == 0
    return capsys.readouterr().out


def test_markdown(monkeypatch, capsys):
    """
    `zoo <model> --markdown` prints a markdown table, to paste into issues and
    PRs: a header, a separator, then one row per size, all with the same cells.
    """
    out = _zoo(monkeypatch, capsys, "mlp", "--markdown")
    table = [line for line in out.splitlines() if line.startswith("|")]
    header, separator, *rows = table
    assert "compute latency (us)" in header
    assert re.fullmatch(r"\|( *:?-+:? *\|)+", separator)
    assert len(rows) > 0
    assert len({line.count("|") for line in table}) == 1


def test_plain_by_default(monkeypatch, capsys):
    out = _zoo(monkeypatch, capsys, "mlp")
    assert "compute latency (us)" in out
    assert "|" not in out
    # The compiler and zoo it measured, under the title.
    assert out.splitlines()[1] == describe_version(benchmark_version())


def test_json_is_a_benchmark_file(monkeypatch, capsys, tmp_path):
    out = tmp_path / "out.json"
    out.write_text(_zoo(monkeypatch, capsys, "mlp", "-j"))
    records = parse_records_from_json(out)
    assert records and {(r["config"], r["kind"]) for r in records} == {("V80", VM)}


def test_markdown_or_json(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["zoo", "mlp", "--markdown", "-j"])
    with pytest.raises(SystemExit):
        zoo.main()
