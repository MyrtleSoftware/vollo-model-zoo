import argparse
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

from beartype import beartype
from beartype.typing import Optional, Sequence
from tqdm import tqdm

from benchmark.version import benchmark_version, describe_version
from vollo_model_zoo import catalog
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
        " ./vollo_<version>_<config>-FPGA.json)",
    )

    parser.add_argument(
        "--fpga",
        action="store_true",
        help="Run on a Vollo card instead of the VM, with the compiler of the "
        "sourced SDK ($VOLLO_SDK)",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        help="With --fpga, a <model> or <model>-<size> to leave out (repeatable)",
    )

    # Imported here to keep the VM's benchmark free of the card's code.
    from vollo_model_zoo import fpga

    fpga.add_card_arguments(parser)

    args = parser.parse_args(argv)

    if args.fpga:
        unknown = fpga.unknown_skips(args.skip)
        if unknown:
            message = f"error: --skip names no model or size: {', '.join(unknown)}"
            print(message, file=sys.stderr)
            return fpga.SETUP_ERROR
        argv = sys.argv[1:] if argv is None else list(argv)
        return fpga.run_benchmark(args, version, ["benchmark.benchmark", *argv])
    if args.skip:
        parser.error("--skip needs --fpga")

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
            results[model][config] = list(map(to_dict, get_results(model, config)))
        except Exception as e:  # noqa: BLE001 -- one broken model mustn't sink the run
            results[model][config] = [{"Error": str(e)}]

    data = {version: results}

    with open(json_output, "w") as f:
        json.dump(data, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
