import argparse
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

from beartype import beartype
from beartype.typing import Optional, Sequence
from tqdm import tqdm

from benchmark.parse import HW, VM
from benchmark.version import benchmark_version, describe_version
from vollo_model_zoo import catalog, fpga
from vollo_model_zoo.vm import (
    CONFIGS,
    get_results,
    to_dict,
)


@beartype
def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Entry point: `python -m benchmark.benchmark`.
    """
    # Identifies the run by both the compiler and the zoo, so that changing a
    # model is as much a reason to re-benchmark as a new SDK release is.
    version = benchmark_version()

    parser = argparse.ArgumentParser(description="Run all models and configurations")

    json_default_output = f"./benchmark/data/vollo_{version}.json"
    parser.add_argument(
        "--json_output",
        type=Path,
        default=None,
        help=f"JSON output file (default: {json_default_output}; with --fpga,"
        " ./vollo_<version>_<config>_hw.json)",
    )

    parser.add_argument(
        "--fpga",
        action="store_true",
        help="Run on a Vollo card instead of the VM, with the compiler of the "
        "SDK (--sdk)",
    )
    fpga.add_card_arguments(parser)

    args = parser.parse_args(argv)

    if args.fpga:
        argv = sys.argv[1:] if argv is None else list(argv)
        return run_on_card(args, version, ["benchmark.benchmark", *argv])

    return run_benchmark(args.json_output or Path(json_default_output), version)


@beartype
def run_benchmark(json_output: Path, version: str) -> int:
    # Every model, including experimental, is benchmarked; experimental sizes
    # are not (see `vm.sweep`)
    models = catalog.models()
    configs = list(CONFIGS)
    results = defaultdict(dict)

    if json_output.exists():
        print(f"Error: JSON output file '{json_output}' already exists")
        return 1
    else:
        json_output.parent.mkdir(parents=True, exist_ok=True)

    for model, config in tqdm(
        product(models, configs),
        desc=f"Benchmarking models ({describe_version(version)})",
        total=len(models) * len(configs),
    ):
        try:
            results[model][config] = {
                VM: list(map(to_dict, get_results(model, config)))
            }
        except Exception as e:  # noqa: BLE001 -- one broken model mustn't sink the run
            results[model][config] = {VM: [{"Error": str(e)}]}

    data = {version: results}

    with open(json_output, "w") as f:
        json.dump(data, f, indent=2)

    return 0


@beartype
def run_on_card(args: argparse.Namespace, version: str, rerun: list[str]) -> int:
    """
    `benchmark --fpga`: every model on a card, at every size but the
    experimental ones. Exits 0 no run failed, 1 a run failed (a `RunError` in
    the JSON), 2 nothing ran on the card, 64 setup error.
    """
    try:
        config, hw_config, card = fpga.setup(args, rerun)
    except fpga.SetupError as e:
        print(f"error: {e}", file=sys.stderr)
        return fpga.SETUP_ERROR
    out = args.json_output or Path(f"vollo_{version}_{config}_{HW}.json")
    if out.exists():
        print(f"error: JSON output file '{out}' already exists", file=sys.stderr)
        return fpga.SETUP_ERROR
    out.parent.mkdir(parents=True, exist_ok=True)
    hw_out = out.with_name(out.stem + ".hw_config.json")
    hw_config.save(str(hw_out))

    results = {}
    entries = []
    for model in catalog.models():
        model_entries = list(fpga.get_results(model, config, hw_config, card))
        if model_entries:
            results[model] = {config: {HW: model_entries}}
            entries += model_entries
            # Written after each model, so a crash keeps what the card has run.
            # Not before the first: a crash there leaves no file to block a re-run.
            out.write_text(json.dumps({version: results}, indent=2))
    if not results:
        out.write_text(json.dumps({version: results}, indent=2))
    print(f"Results written to {out}, the card's hw config to {hw_out}")

    failed = [entry for entry in entries if fpga.has_run_error(entry)]
    if failed:
        print(f"{len(failed)} entries with a RunError in {out}")
        return 1
    if not any(fpga.ran(entry) for entry in entries):
        print("No size ran on this card: nothing was tested")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
