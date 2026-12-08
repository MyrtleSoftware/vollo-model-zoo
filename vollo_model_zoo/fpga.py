"""
The zoo on a Vollo card: `zoo <model> --fpga` prints `zoo`'s table with the
card's latencies, `benchmark --fpga` writes every model's results as JSON in the
shape of `benchmark/data/*.json`, under `<config>-FPGA`.

Needs a sourced SDK (`$VOLLO_SDK`): the command re-runs itself with the SDK's
compiler (`use_sdk_compiler`). Each size is compiled for the card's hw config,
saved, and run by the SDK's `vollo-example` twice: back to back (contiguous)
and spaced. Card latencies include host<->accelerator IO, unlike the VM's.
"""

import argparse
import copy
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path

import vollo_compiler as vc
from beartype import beartype
from beartype.typing import Generator, Optional, Sequence, TypeIs, cast

from vollo_model_zoo import catalog, vm, zoo

# Appended to the zoo config's name in card results (`V80-FPGA`). The same as
# `benchmark/parse.py`'s, which reads them; that can't import this, as the
# benchmark website is built without the zoo installed.
FPGA_SUFFIX = "-FPGA"

# Fields a card may report differently from the zoo: ignored when matching
# hardware, then used in order to tell twin configs apart.
_TIE_BREAKS = ("name", "clock_mhz")

# Exit code of a setup error (no card, no SDK, a bad argument).
SETUP_ERROR = 64


class SetupError(Exception):
    pass


@beartype
def _same_hardware(hw_config: vc.Config, name: str) -> bool:
    """
    Whether `hw_config` is the zoo config `name`, ignoring `_TIE_BREAKS`.
    """
    zoo_config = copy.copy(vm.CONFIGS[name])
    for field in _TIE_BREAKS:
        setattr(zoo_config, field, getattr(hw_config, field))
    return hw_config == zoo_config


@beartype
def detect_config(hw_config: vc.Config) -> str:
    """
    The one zoo config a card's hw config is; no match, or several, is a
    ValueError.

    Configs are matched on hardware alone, then twins (`V80`/`V80LL` differ in
    clock, `IA-420f`/`NT400D11` in name) are told apart by `_TIE_BREAKS`. A
    tie-break matching none of them is ignored.
    """
    matches = [name for name in vm.CONFIGS if _same_hardware(hw_config, name)]

    for field in _TIE_BREAKS:
        value = getattr(hw_config, field)
        same = [name for name in matches if getattr(vm.CONFIGS[name], field) == value]
        matches = same or matches

    if len(matches) != 1:
        raise ValueError(
            f"the card's hw config ({hw_config.name}, {hw_config.num_cores} cores, "
            f"block size {hw_config.block_size}, {hw_config.clock_mhz} MHz) "
            f"matches {matches or 'no zoo config'}; "
            f"pass --config, one of {list(vm.CONFIGS)}"
        )
    return matches[0]


# The SDK


@beartype
def _sdk() -> Path:
    if not os.environ.get("VOLLO_SDK"):
        raise SetupError("VOLLO_SDK is not set; run 'source setup.sh' from the SDK")
    return Path(os.environ["VOLLO_SDK"])


@beartype
def _sdk_version() -> str:
    wheels = list((_sdk() / "python").glob("vollo_compiler-*.whl"))
    if len(wheels) != 1:
        raise SetupError(
            f"expected one vollo_compiler wheel in {_sdk() / 'python'}, "
            f"found {len(wheels)}"
        )
    return wheels[0].name.split("-")[1]


# Set on re-running a command with the SDK's compiler, so it can't loop.
_RERUN = "VOLLO_MODEL_ZOO_SDK_RERUN"


@beartype
def use_sdk_compiler(rerun: Sequence[str]) -> None:
    """
    Returns if the compiler is `$VOLLO_SDK`'s, else replaces this process with
    `python -m <rerun>` under `uv run --with` the SDK's wheels: the project's
    venv keeps the locked ones. The zoo's own requirements go along, so uv
    refuses an SDK below their floors.
    """
    version = _sdk_version()
    installed = importlib.metadata.version("vollo-compiler")
    if installed == version:
        return
    if os.environ.get(_RERUN):
        raise SetupError(f"ran with vollo-compiler {version}, but got {installed}")
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        raise SetupError("running with the SDK's compiler needs uv on PATH")

    floors = [
        requirement
        for requirement in importlib.metadata.requires("vollo-model-zoo") or []
        if requirement.startswith(("vollo-compiler", "vollo-torch"))
    ]
    pins = [f"vollo-compiler=={version}", f"vollo-torch=={version}", *floors]
    print(f"Re-running with the SDK's vollo-compiler {version}", file=sys.stderr)
    os.environ[_RERUN] = "1"
    os.execv(
        uv,
        [
            uv,
            "run",
            *("--find-links", str(_sdk() / "python")),
            *(arg for pin in pins for arg in ("--with", pin)),
            *("python", "-m", *rerun),
        ],
    )


@beartype
def read_hw_config(device: str) -> vc.Config:
    """
    The hw config of the card `device` (a BDF or an index), by `vollo-tool`.
    """
    tool = _sdk() / "bin" / "vollo-tool"
    try:
        run = subprocess.run(
            [str(tool), "read-hw-config", device],
            check=True,
            capture_output=True,
            text=True,
        )
        hw_config = json.loads(run.stdout)[0]["hw_config"]
    except (OSError, subprocess.CalledProcessError, ValueError, LookupError) as e:
        raise SetupError(f"can't read the hw config of device {device}: {e}") from e
    # `Config` loads only from a file.
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(hw_config, f)
        f.flush()
        return vc.Config.load(f.name)


@beartype
def build_example() -> Path:
    """
    The SDK's `vollo-example`, built once per SDK version in the user's cache.
    """
    source = _sdk() / "example"
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    version = importlib.metadata.version("vollo-compiler")
    build = cache / "vollo-model-zoo" / "example" / version
    example = build / "vollo-example"
    if example.exists():
        return example

    build.mkdir(parents=True, exist_ok=True)
    try:
        for file in [*source.glob("*.h"), *source.glob("*.c"), source / "Makefile"]:
            shutil.copy(file, build)
        subprocess.run(["make", "vollo-example"], cwd=build, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise SetupError(f"building vollo-example in {build} failed: {e}") from e
    return example


# Running


# What an entry reads of `vollo-example --json`; each must be a number > 0.
_RUN_KEYS = [("metrics", "latency_us", "mean"), ("metrics", "latency_us", "p99")]
_MISSING = object()


@beartype
def _is_number(value: object) -> TypeIs[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@beartype
def _get(output: object, path: tuple[str, ...]) -> object:
    for key in path:
        if not isinstance(output, dict) or key not in output:
            return _MISSING
        output = output[key]
    return output


@beartype
def _checked(output: object) -> dict:
    """
    A run's output, or its `RunError` if a number an entry reads is missing,
    not finite or not positive.
    """
    values = {".".join(path): _get(output, path) for path in _RUN_KEYS}
    numbers = {key: value for key, value in values.items() if _is_number(value)}
    missing = [key for key in values if key not in numbers]
    if missing:
        return {"RunError": f"vollo-example output lacks {', '.join(missing)}"}
    bad = [
        f"{key} = {value}"
        for key, value in numbers.items()
        if not (math.isfinite(value) and value > 0)
    ]
    if bad:
        return {"RunError": f"vollo-example output has {', '.join(bad)}"}
    return cast(dict, output)  # a dict, as `_get` found the keys in it


@beartype
@dataclass
class Card:
    """
    Runs programs on one card with `vollo-example`. Once a run times out, the
    card is assumed stuck: `timed_out` is set and nothing else is run.
    """

    example: Path
    device: str
    num_inferences: int = 100_000
    spacing_ns: int = 20_000
    timeout_s: float = 600.0
    timed_out: bool = False

    def run(self, program: Path, index: int, kind: str) -> dict:
        """
        One run of model `index` of `program`: its output, or `{"RunError": msg}`.
        """
        spacing = ["--inference-spacing-ns", str(self.spacing_ns)]
        command = [
            str(self.example),
            *("--device", self.device),
            *("--model-index", str(index)),
            f"--num-inferences={self.num_inferences}",
            "--raw-buffer-api",
            *(spacing if kind == "spaced" else []),
            *("--json", str(program)),
        ]
        print(f"Running {program.stem} model {index} ({kind})", file=sys.stderr)
        try:
            run = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            self.timed_out = True
            return {"RunError": f"timed out after {self.timeout_s:g}s"}
        if run.returncode != 0:
            return {"RunError": f"vollo-example exited with {run.returncode}"}
        try:
            return _checked(json.loads(run.stdout))
        except ValueError:
            return {"RunError": "vollo-example did not print valid JSON"}


@beartype
def _measured(run: dict) -> bool:
    return "RunError" not in run


@beartype
def _stats(run: dict) -> dict:
    """
    A run's latency stats, as floats (a C program may print 3.0 as `3`), or
    its error.
    """
    if not _measured(run):
        return run
    latency = run["metrics"]["latency_us"]
    median = latency.get("median")
    return {
        "mean": float(latency["mean"]),
        "median": float(median) if _is_number(median) else None,
        "p99": float(latency["p99"]),
    }


@beartype
def _latency(run: dict) -> Optional[dict]:
    return {"microseconds": _stats(run)["mean"]} if _measured(run) else None


_TIMED_OUT = {"Skipped": "not run after an earlier run timed out"}


@beartype
def _entry(ok: vm.Ok, name: str, index: int, card: Card, program: Path) -> dict:
    """
    Model `index` of a compiled size: its `Ok`, with the card's latencies (null
    for a run that failed) and both runs' stats under `hardware`, or the
    contiguous run's `RunError` if both failed.
    """
    if card.timed_out:
        return _TIMED_OUT
    contiguous = card.run(program, index, "contiguous")
    if card.timed_out:
        spaced = {"RunError": "not run after the contiguous run timed out"}
    else:
        spaced = card.run(program, index, "spaced")
    if not _measured(contiguous) and not _measured(spaced):
        return contiguous

    entry = vm.to_dict(ok)
    entry["Ok"].update(
        # The spaced run's mean is the latency of one inference at a time, as
        # the VM's `spaced=True`; the contiguous one's, back to back.
        latency_spaced=_latency(spaced),
        latency_contiguous=_latency(contiguous),
        hardware=dict(
            name=name,
            model_index=index,
            contiguous=_stats(contiguous),
            spaced=_stats(spaced),
        ),
    )
    return entry


@beartype
def _size_results(
    model: str, size: str, config: str, hw_config: vc.Config, card: Card, dir: Path
) -> list[dict]:
    name = f"{model}-{size}"
    # Outside the `try`: building a size is zoo code, so what it raises is a
    # zoo bug, as on the VM path. Built for the card's hw config, which an
    # `instance` may read (e.g. `config.num_cores`).
    built = catalog.build(model, size, hw_config)
    program_path = dir / f"{name}.vollo"
    try:
        program = vm.compile_instance(built, hw_config)
        oks = vm.program_results(built, program, config + FPGA_SUFFIX)
        program.save(str(program_path))
    except (vm.ZooArgumentError, MemoryError):
        # Not the SDK's doing, so not a compile result.
        raise
    except (vc.AllocationError, vc.SaveError, ValueError) as e:
        # As the VM records them.
        print(f"{name}: {type(e).__name__}: {e}", file=sys.stderr)
        return [vm.to_dict(e)]
    except Exception as e:  # noqa: BLE001 -- one size mustn't sink the run
        print(f"{name}: compile error\n{traceback.format_exc()}", file=sys.stderr)
        return [{"CompileError": "".join(traceback.format_exception_only(e)).strip()}]

    try:
        return [_entry(ok, name, i, card, program_path) for i, ok in enumerate(oks)]
    finally:
        program_path.unlink(missing_ok=True)


@beartype
def _skipped(skips: Sequence[str], model: str, size: str) -> bool:
    return any(skip in (model, f"{model}-{size}") for skip in skips)


@beartype
def get_results(
    model: str,
    config: str,
    hw_config: vc.Config,
    card: Card,
    skips: Sequence[str] = (),
) -> Generator[dict]:
    """
    The card's results of each size of `model` swept on `hw_config` (see
    `vm.in_sweep`) and not in `skips`, as `vm.to_dict` entries plus
    `RunError`, `CompileError` and `Skipped`.
    """
    with tempfile.TemporaryDirectory() as dir:
        for size, arguments in catalog.named_sizes(model).items():
            if vm.in_sweep(arguments, hw_config) and not _skipped(skips, model, size):
                yield from _size_results(
                    model, size, config, hw_config, card, Path(dir)
                )


# Commands


@beartype
def add_card_arguments(parser: argparse.ArgumentParser, *, config: bool = True) -> None:
    """
    The options of `--fpga`; `config=False` for a parser (`zoo`'s) with its
    own `--config`, read as the card's config.
    """
    card = parser.add_argument_group("card (with --fpga)")
    card.add_argument(
        "--device",
        default=os.environ.get("VOLLO_CARD_BDF", "0"),
        help="card BDF or index (default: $VOLLO_CARD_BDF or 0)",
    )
    if config:
        card.add_argument(
            "--config",
            choices=list(vm.CONFIGS),
            help="zoo config of the card (default: detected from it)",
        )
    card.add_argument(
        "--example",
        type=Path,
        help="vollo-example to run (default: built from $VOLLO_SDK/example)",
    )
    card.add_argument("--num-inferences", type=int, default=100_000)
    card.add_argument("--spacing-ns", type=int, default=20_000)
    card.add_argument("--timeout", type=float, default=600.0, help="per run, seconds")


@beartype
def _setup(args: argparse.Namespace) -> tuple[str, vc.Config, Card]:
    hw_config = read_hw_config(args.device)
    if args.config is None:
        try:
            config = detect_config(hw_config)
        except ValueError as e:
            raise SetupError(str(e)) from e
    else:
        config = args.config
        if not _same_hardware(hw_config, config):
            print(
                f"note: the card's hw config isn't the zoo's {config}", file=sys.stderr
            )
    card = Card(
        example=args.example or build_example(),
        device=args.device,
        num_inferences=args.num_inferences,
        spacing_ns=args.spacing_ns,
        timeout_s=args.timeout,
    )
    return config, hw_config, card


@beartype
def run_model(
    model: str,
    args: argparse.Namespace,
    use_json: bool,
    markdown: bool,
    rerun: Sequence[str],
) -> int:
    """
    `zoo <model> --fpga`: `zoo`'s output, with the card's latencies. `args`
    has `add_card_arguments`' options and `zoo`'s `--config`; `rerun` is this
    command as `python -m` arguments (see `use_sdk_compiler`).
    """
    try:
        use_sdk_compiler(rerun)
        config, hw_config, card = _setup(args)
    except SetupError as e:
        print(f"error: {e}", file=sys.stderr)
        return SETUP_ERROR
    results = list(get_results(model, config, hw_config, card))

    if use_json:
        print(json.dumps({model: results}))
        return 0
    zoo.print_table(
        results,
        title=f"Card results for model '{model}' on {config}{FPGA_SUFFIX}:",
        latency="latency (us)",
        note="Note: These latencies are measured on a card, so they include "
        "host<->accelerator IO",
        markdown=markdown,
    )
    return 0


@beartype
def _has_run_error(entry: dict) -> bool:
    if "RunError" in entry:
        return True
    hardware = entry.get("Ok", {}).get("hardware", {})
    return any(not _measured(run) for run in hardware.values() if isinstance(run, dict))


@beartype
def _ran(entry: dict) -> bool:
    return any(key in entry for key in ("Ok", "RunError", "Skipped"))


@beartype
def unknown_skips(skips: Sequence[str]) -> list[str]:
    """
    The `--skip`s naming no model or size: a typo must not run what the caller
    meant to exclude.
    """
    known = {
        name
        for model in catalog.models()
        for name in (model, *(f"{model}-{size}" for size in catalog.named_sizes(model)))
    }
    return [skip for skip in skips if skip not in known]


@beartype
def run_benchmark(args: argparse.Namespace, version: str, rerun: Sequence[str]) -> int:
    """
    `benchmark --fpga`: every model on a card, at every size but the
    experimental ones. `args` has `add_card_arguments`' options, `--skip` and
    `--json_output` (None for the default); `rerun` as `run_model`'s. Exit
    codes: 0 no run failed, 1 a run failed (a `RunError` in the JSON), 2
    nothing compiled, 64 setup error.
    """
    try:
        use_sdk_compiler(rerun)
        config, hw_config, card = _setup(args)
    except SetupError as e:
        print(f"error: {e}", file=sys.stderr)
        return SETUP_ERROR
    out = args.json_output or Path(f"vollo_{version}_{config}{FPGA_SUFFIX}.json")
    if out.exists():
        print(f"error: JSON output file '{out}' already exists", file=sys.stderr)
        return SETUP_ERROR
    out.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    for model in catalog.models():
        entries = list(get_results(model, config, hw_config, card, args.skip))
        if entries:
            results[model] = {config + FPGA_SUFFIX: entries}

    out.write_text(json.dumps({version: results}, indent=2))
    hw_out = out.with_name(out.stem + ".hw_config.json")
    hw_config.save(str(hw_out))
    print(f"Results written to {out}, the card's hw config to {hw_out}")

    entries = [
        entry for model in results.values() for entry in model[config + FPGA_SUFFIX]
    ]
    failed = [entry for entry in entries if _has_run_error(entry)]
    if failed:
        print(f"{len(failed)} entries with a RunError in {out}")
        return 1
    if not any(_ran(entry) for entry in entries):
        print("No size compiled for this card: nothing was tested")
        return 2
    return 0
