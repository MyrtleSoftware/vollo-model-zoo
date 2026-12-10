"""
Tests of `vollo_model_zoo/fpga.py` without a card: config detection, running
fake `vollo-example`s, and the results `zoo --fpga` / `benchmark --fpga` report.

A fake run's output has the shape `fpga.py` reads of `vollo-example --json`:
`metrics.latency_us.{mean,median,p99}`.
"""

import importlib.metadata
import inspect
import json
import os
import sys
from pathlib import Path

import pytest
import vollo_compiler as vc

from benchmark import benchmark
from benchmark.parse import HW, parse_records_from_json
from vollo_model_zoo import catalog, fpga, vm, zoo

HW_CONFIG = vm.CONFIGS["V80"]


def _output(mean=1.5, median=1.4, p99=3.0) -> dict:
    return dict(metrics=dict(latency_us=dict(mean=mean, median=median, p99=p99)))


STATS = dict(mean=1.5, median=1.4, p99=3.0)


class FakeCard(fpga.Card):
    """A card whose runs are `run(program, index, kind)`, by default `_output()`."""

    def __init__(self, run=None):
        super().__init__(example=Path("vollo-example"), device="0")
        self.runs = []
        self._run = run or (lambda program, index, kind: _output())

    def run(self, program, index, kind):
        assert program.exists()
        self.runs.append((program.stem, index, kind))
        return self._run(program, index, kind)


def _slp_sizes() -> list[str]:
    return list(catalog.named_sizes("slp"))


def _results(model="slp", card=None) -> list[dict]:
    card = card or FakeCard()
    return list(fpga.get_results(model, "V80", HW_CONFIG, card))


def _first_size_only(monkeypatch):
    named_sizes = catalog.named_sizes
    monkeypatch.setattr(
        catalog, "named_sizes", lambda model: dict(list(named_sizes(model).items())[:1])
    )


def _executable(path: Path, script: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{script}")
    path.chmod(0o755)
    return path


# Config detection


def _loaded(name: str, tmp_path) -> vc.Config:
    path = tmp_path / "hw_config.json"
    vm.CONFIGS[name].save(str(path))
    return vc.Config.load(str(path))


@pytest.mark.parametrize("name", list(vm.CONFIGS))
def test_detect_config_of_every_zoo_config(name, tmp_path):
    """A card reporting exactly a zoo config is detected as it, twins included."""
    assert fpga.detect_config(_loaded(name, tmp_path)) == name


@pytest.mark.parametrize("name", ["V80", "V80LL"])
def test_detect_config_tells_v80_from_v80ll_by_clock(name, tmp_path):
    loaded = _loaded(name, tmp_path)
    loaded.name = "renamed-by-some-release"
    assert fpga.detect_config(loaded) == name


def test_detect_config_ignores_a_name_and_clock_it_does_not_know(tmp_path):
    """Hardware alone is enough when only one config is that hardware."""
    loaded = _loaded("IA-840f", tmp_path)
    loaded.name = "renamed-by-some-release"
    loaded.clock_mhz = 123.0
    assert fpga.detect_config(loaded) == "IA-840f"


def test_detect_config_is_an_error_when_twins_cannot_be_told_apart(tmp_path):
    """IA-420f and NT400D11 are one hardware at one clock: nothing to choose on."""
    if not {"IA-420f", "NT400D11"} <= vm.CONFIGS.keys():
        pytest.skip("this SDK lacks one of the twin configs")
    loaded = _loaded("IA-420f", tmp_path)
    loaded.name = "renamed-by-some-release"
    with pytest.raises(ValueError, match="IA-420f.*NT400D11"):
        fpga.detect_config(loaded)


def test_read_hw_config_from_vollo_tool(tmp_path, monkeypatch):
    path = tmp_path / "v80.json"
    HW_CONFIG.save(str(path))
    (tmp_path / "bin").mkdir()
    _executable(
        tmp_path / "bin" / "vollo-tool",
        "import json\n"
        f"hw_config = json.load(open({str(path)!r}))\n"
        "print(json.dumps([{'hw_config': hw_config}]))\n",
    )
    monkeypatch.setenv("VOLLO_SDK", str(tmp_path))
    assert fpga.read_hw_config("0") == HW_CONFIG


def test_read_hw_config_failing_is_a_setup_error(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    _executable(tmp_path / "bin" / "vollo-tool", "import sys\nsys.exit(1)\n")
    monkeypatch.setenv("VOLLO_SDK", str(tmp_path))
    with pytest.raises(fpga.SetupError, match="device 0"):
        fpga.read_hw_config("0")
    monkeypatch.delenv("VOLLO_SDK")
    with pytest.raises(fpga.SetupError, match="--sdk"):
        fpga.read_hw_config("0")


def test_source_sdk_sets_up_what_sourcing_would(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLLO_SDK", "/elsewhere")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")

    # `--sdk` wins over `$VOLLO_SDK`; a re-run's second call changes nothing.
    fpga.source_sdk(tmp_path)
    fpga.source_sdk(None)

    sdk = tmp_path.resolve()
    assert os.environ["VOLLO_SDK"] == str(sdk)
    assert os.environ["LD_LIBRARY_PATH"] == f"{sdk}/lib:/usr/lib"

    monkeypatch.delenv("VOLLO_SDK")
    with pytest.raises(fpga.SetupError, match="--sdk"):
        fpga.source_sdk(None)


# Running with the SDK's compiler


INSTALLED = importlib.metadata.version("vollo-compiler")


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    """A `$VOLLO_SDK` of version `INSTALLED`, re-running nothing."""
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / f"vollo_compiler-{INSTALLED}-py3-none-any.whl").touch()
    monkeypatch.setenv("VOLLO_SDK", str(tmp_path))
    monkeypatch.setenv("UV", "/bin/uv")
    monkeypatch.delenv(fpga._RERUN, raising=False)
    reruns = []

    def execv(path, args):
        reruns.append(args)
        raise SystemExit  # as the process would be gone

    monkeypatch.setattr(fpga.os, "execv", execv)
    return reruns


def _sdk_of(version: str):
    (wheel,) = Path(os.environ["VOLLO_SDK"], "python").iterdir()
    wheel.rename(wheel.with_name(f"vollo_compiler-{version}-py3-none-any.whl"))


def test_the_sdks_compiler_runs_as_is(sdk):
    fpga.use_sdk_compiler(["vollo_model_zoo.zoo", "slp", "--fpga"])
    assert sdk == []


def test_another_compiler_reruns_with_the_sdks(sdk):
    _sdk_of("99.0.0")
    with pytest.raises(SystemExit):
        fpga.use_sdk_compiler(["vollo_model_zoo.zoo", "slp", "--fpga"])
    ((uv, run, *options),) = sdk
    assert (uv, run) == ("/bin/uv", "run")
    assert options[:2] == ["--find-links", os.environ["VOLLO_SDK"] + "/python"]
    assert "vollo-compiler==99.0.0" in options and "vollo-torch==99.0.0" in options
    # The floors, for uv to refuse an older SDK.
    assert any(option.startswith("vollo-compiler>=") for option in options)
    assert options[-5:] == ["python", "-m", "vollo_model_zoo.zoo", "slp", "--fpga"]
    assert os.environ[fpga._RERUN]


def test_a_rerun_still_on_another_compiler_is_a_setup_error(sdk, monkeypatch):
    _sdk_of("99.0.0")
    monkeypatch.setenv(fpga._RERUN, "1")
    with pytest.raises(fpga.SetupError, match="99.0.0"):
        fpga.use_sdk_compiler(["vollo_model_zoo.zoo"])
    assert sdk == []


def test_an_sdk_without_one_wheel_is_a_setup_error(sdk):
    _sdk_of("99.0.0")
    Path(os.environ["VOLLO_SDK"], "python", "vollo_compiler-1-x.whl").touch()
    with pytest.raises(fpga.SetupError, match="found 2"):
        fpga.use_sdk_compiler(["vollo_model_zoo.zoo"])


# One run of vollo-example


def _card(tmp_path, script: str, timeout_s: float = 600.0) -> fpga.Card:
    example = _executable(tmp_path / "vollo-example", script)
    return fpga.Card(example=example, device="3", spacing_ns=7, timeout_s=timeout_s)


def _prints(output) -> str:
    return f"import json\nprint(json.dumps({output!r}))\n"


def test_run_reads_the_output_and_passes_the_options(tmp_path):
    args = tmp_path / "args.json"
    card = _card(
        tmp_path,
        f"import json, sys\njson.dump(sys.argv[1:], open({str(args)!r}, 'a'))\n"
        + _prints(_output()),
    )
    program = tmp_path / "p.vollo"
    assert card.run(program, 1, "contiguous") == _output()
    contiguous = json.loads(args.read_text())
    args.unlink()
    assert card.run(program, 1, "spaced") == _output()
    spaced = json.loads(args.read_text())

    for argv in (contiguous, spaced):
        assert argv[-2:] == ["--json", str(program)]
        assert argv[argv.index("--device") + 1] == "3"
        assert argv[argv.index("--model-index") + 1] == "1"
    assert "--inference-spacing-ns" not in contiguous
    assert spaced[spaced.index("--inference-spacing-ns") + 1] == "7"


MEAN, P99 = "metrics.latency_us.mean", "metrics.latency_us.p99"


@pytest.mark.parametrize(
    "script, error",
    [
        pytest.param("import sys; sys.exit(3)", "exited with 3", id="exit"),
        pytest.param("print('x')", "did not print valid JSON", id="not-json"),
        pytest.param(_prints({}), f"output lacks {MEAN}, {P99}", id="empty"),
        pytest.param(
            _prints(_output(mean=None)), f"output lacks {MEAN}", id="null-mean"
        ),
        pytest.param(_prints(_output(mean=0)), f"output has {MEAN} = 0", id="zero"),
    ],
)
def test_run_records_a_failure_as_its_run_error(script, error, tmp_path):
    card = _card(tmp_path, script)
    run = card.run(tmp_path / "p.vollo", 0, "spaced")
    assert run == {"RunError": f"vollo-example {error}"}
    assert not card.timed_out


def test_run_timing_out_stops_the_card(tmp_path):
    card = _card(tmp_path, "import time\ntime.sleep(10)\n", timeout_s=0.2)
    assert card.run(tmp_path / "p.vollo", 0, "contiguous") == {
        "RunError": "timed out after 0.2s"
    }
    assert card.timed_out


# Results


def test_results_of_every_size(capsys):
    card = FakeCard(
        lambda program, index, kind: _output(mean=3 if kind == "spaced" else 2)
    )
    results = _results(card=card)
    assert len(results) == len(_slp_sizes())

    compiled = [entry["Ok"] for entry in results if "Ok" in entry]
    assert compiled, "slp should fit a V80"
    for ok, (name, _, _) in zip(compiled, card.runs[::2]):
        assert ok["config"] == "V80"
        assert ok["param_count"] > 0 and ok["cycle_count"] > 0
        # Each latency is its run's mean, as a float.
        assert ok["latency_spaced"] == {"microseconds": 3.0}
        assert ok["latency_contiguous"] == {"microseconds": 2.0}
        assert type(ok["latency_spaced"]["microseconds"]) is float
        assert ok["hardware"]["name"] == name
        assert ok["hardware"]["model_index"] == 0
        assert ok["hardware"]["contiguous"] == dict(mean=2.0, median=1.4, p99=3.0)
    # Each compiled size runs contiguous, then spaced.
    assert [kind for _, _, kind in card.runs] == ["contiguous", "spaced"] * len(
        compiled
    )
    json.dumps(results)


@pytest.mark.parametrize("failed", ["contiguous", "spaced"])
def test_one_run_failing_keeps_the_other(failed):
    error = {"RunError": "vollo-example exited with 1"}
    card = FakeCard(lambda program, index, kind: error if kind == failed else _output())
    ok = next(entry["Ok"] for entry in _results(card=card) if "Ok" in entry)
    other = {"contiguous": "spaced", "spaced": "contiguous"}[failed]
    assert ok[f"latency_{failed}"] is None
    assert ok[f"latency_{other}"] == {"microseconds": 1.5}
    assert ok["hardware"][failed] == error
    assert ok["hardware"][other] == STATS


def test_both_runs_failing_is_a_run_error():
    def run(program, index, kind):
        return {"RunError": f"{kind} failed"}

    results = _results(card=FakeCard(run))
    assert {"RunError": "contiguous failed"} in results
    assert not any("Ok" in entry for entry in results)


def test_a_timeout_skips_every_later_run():
    def run(program, index, kind):
        card.timed_out = True
        return {"RunError": "timed out after 600s"}

    card = FakeCard(run)
    first, *rest = [
        entry for entry in _results(card=card) if "AllocationError" not in entry
    ]
    assert first == {"RunError": "timed out after 600s"}
    assert rest and all(entry == fpga._TIMED_OUT for entry in rest)
    assert len(card.runs) == 1


@pytest.mark.parametrize(
    "error, entry",
    [
        # As the VM records them.
        (vc.AllocationError("too big"), {"AllocationError": 0}),
        (vc.SaveError("too big"), {"SaveError": 1}),
        (ValueError("bad op"), {"ValueError": "bad op"}),
        # Anything else, with its whole message.
        (RuntimeError("a\nb"), {"CompileError": "RuntimeError: a\nb"}),
        (AssertionError("x"), {"CompileError": "AssertionError: x"}),
    ],
    ids=["allocation", "save", "value", "runtime", "assertion"],
)
def test_a_size_that_fails_to_compile(error, entry, monkeypatch):
    def fails(built, config):
        raise error

    monkeypatch.setattr(vm, "compile_instance", fails)
    card = FakeCard()
    assert _results(card=card) == [entry] * len(_slp_sizes())
    assert card.runs == []


@pytest.mark.parametrize(
    "error", [vm.ZooArgumentError("bogus boards"), MemoryError("bogus")]
)
def test_an_error_not_the_sdks_is_not_a_compile_error(error, monkeypatch):
    def raises(built, config):
        raise error

    monkeypatch.setattr(vm, "compile_instance", raises)
    with pytest.raises(type(error), match="bogus"):
        _results()


@pytest.mark.parametrize("error", [AssertionError("bogus"), ValueError("bogus")])
def test_a_bug_building_a_size_is_not_a_compile_error(error, monkeypatch):
    def build(model, size, config):
        raise error

    monkeypatch.setattr(catalog, "build", build)
    with pytest.raises(type(error), match="bogus"):
        _results()


def test_skips_a_size_for_several_boards(monkeypatch):
    """Compiled for one board's cores, it would measure something else."""
    build = catalog.build
    monkeypatch.setattr(catalog, "build", lambda *args: {**build(*args), "boards": 4})
    card = FakeCard()
    assert _results(card=card) == [{"Skipped": "needs 4 boards"}] * len(_slp_sizes())
    assert card.runs == []


def test_sweeps_on_the_cards_hw_config(monkeypatch):
    """A size is swept, features included, against the card's hw config."""
    asked = []

    def in_sweep(size, config):
        asked.append(config)
        return False

    monkeypatch.setattr(vm, "in_sweep", in_sweep)
    assert _results() == []
    assert asked and all(config is HW_CONFIG for config in asked)


def test_a_multi_model_size_has_an_entry_per_model(monkeypatch):
    _first_size_only(monkeypatch)
    card = FakeCard()
    results = _results("rnnt", card)
    assert len(results) > 1
    assert [entry["Ok"]["hardware"]["model_index"] for entry in results] == list(
        range(len(results))
    )
    assert len({entry["Ok"]["meta"]["prog"] for entry in results}) == len(results)


def test_program_results_match_vollo_info():
    """The saved program is the one the VM measures."""
    name = _slp_sizes()[0]
    built = catalog.build("slp", name, "V80")
    program = vm.compile_instance(built, vm.CONFIGS["V80"])
    (result,) = vm.program_results(built, program, "V80")
    assert result == vm.vollo_info(**catalog.build("slp", name, "V80"), config="V80")


def _named_parameters(fn) -> set[str]:
    return {
        parameter.name
        for parameter in inspect.signature(fn).parameters.values()
        if parameter.kind is not parameter.VAR_KEYWORD
    }


def test_compile_instance_compiles_every_argument_vollo_info_takes():
    """An argument `vollo_info` gained would otherwise go through
    `_vollo_compile`'s `**kwargs` to `to_nnir`, and fail there as if the SDK had."""
    handled = {"meta", "boards"}
    assert _named_parameters(vm.vollo_info) - handled <= _named_parameters(
        vm._vollo_compile
    )
    assert _named_parameters(vm.vollo_multi_model_info) <= _named_parameters(
        vm._compile_entries
    )


def test_compile_instance_rejects_several_boards():
    built = catalog.build("slp", _slp_sizes()[0], "V80")
    with pytest.raises(vm.ZooArgumentError, match="4 boards"):
        vm.compile_instance({**built, "boards": 4}, vm.CONFIGS["V80"])
    vm.compile_instance({**built, "boards": 1}, vm.CONFIGS["V80"])


# Commands


@pytest.fixture
def card(monkeypatch):
    """`zoo --fpga` / `benchmark --fpga` find a V80 with this card."""
    card = FakeCard()
    monkeypatch.setattr(fpga, "setup", lambda args, rerun: ("V80", HW_CONFIG, card))
    # `benchmark --fpga` runs only `slp`, to keep it quick.
    monkeypatch.setattr(catalog, "models", lambda: ["slp"])
    return card


def _benchmark(out, *args: str) -> int:
    return benchmark.main(["--fpga", "--json_output", str(out), *args])


def test_benchmark_writes_the_results_json(card, tmp_path, monkeypatch):
    out = tmp_path / "results.json"
    assert _benchmark(out) == 0

    (data,) = json.loads(out.read_text()).values()
    assert list(data) == ["slp"]
    assert list(data["slp"]) == ["V80"]
    assert list(data["slp"]["V80"]) == [HW]
    assert len(data["slp"]["V80"][HW]) == len(_slp_sizes())
    assert vc.Config.load(str(tmp_path / "results.hw_config.json")) == HW_CONFIG

    # `report` and the website read it as the card's.
    records = parse_records_from_json(out)
    assert records and {(r["config"], r["kind"]) for r in records} == {("V80", HW)}


def test_benchmark_keeps_each_model_written_before_a_crash(card, tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "models", lambda: ["slp", "mlp"])
    get_results = fpga.get_results

    def crash_on_mlp(model, *args):
        if model == "mlp":
            raise KeyboardInterrupt
        return get_results(model, *args)

    monkeypatch.setattr(fpga, "get_results", crash_on_mlp)
    out = tmp_path / "results.json"
    with pytest.raises(KeyboardInterrupt):
        _benchmark(out)
    (data,) = json.loads(out.read_text()).values()
    assert list(data) == ["slp"]


def test_benchmark_crashing_on_the_first_model_leaves_no_file(
    card, tmp_path, monkeypatch
):
    def crash(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(fpga, "get_results", crash)
    out = tmp_path / "results.json"
    with pytest.raises(KeyboardInterrupt):
        _benchmark(out)
    assert not out.exists()


def test_benchmark_exit_codes(card, tmp_path, monkeypatch):
    out = tmp_path / "out.json"

    # A run that failed, even one of two.
    card._run = lambda program, index, kind: (
        {"RunError": "x"} if kind == "spaced" else _output()
    )
    assert _benchmark(out) == 1
    # Records with a null latency don't cost `parse` the file.
    assert any(r["latency_spaced"] is None for r in parse_records_from_json(out))

    # Refuses to overwrite a result.
    assert _benchmark(out) == fpga.SETUP_ERROR

    # Nothing compiled.
    monkeypatch.setattr(vm, "compile_instance", lambda built, config: 1 / 0)
    out = tmp_path / "none.json"
    assert _benchmark(out) == 2


def test_benchmark_with_every_size_skipped_ran_nothing(card, tmp_path, monkeypatch):
    build = catalog.build
    monkeypatch.setattr(catalog, "build", lambda *args: {**build(*args), "boards": 4})
    assert _benchmark(tmp_path / "out.json") == 2
    assert card.runs == []


def _zoo(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["zoo", *args])
    return zoo.main()


def test_zoo_fpga_prints_a_markdown_table(card, capsys, monkeypatch):
    assert _zoo(monkeypatch, "slp", "--fpga", "--markdown") == 0
    out = capsys.readouterr().out
    table = [line for line in out.splitlines() if line.startswith("|")]
    header, _, *rows = table
    assert "latency (us)" in header and "compute latency" not in header
    assert len(rows) == len(card.runs) // 2
    assert "on a V80 card" in out and "measured on a card" in out


def test_zoo_fpga_json(card, capsys, monkeypatch):
    assert _zoo(monkeypatch, "slp", "--fpga", "-j") == 0
    (entries,) = json.loads(capsys.readouterr().out).values()
    assert len(entries) == len(_slp_sizes())
