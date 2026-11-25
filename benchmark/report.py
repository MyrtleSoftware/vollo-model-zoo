import argparse
import sys
from itertools import groupby
from pathlib import Path

from beartype import beartype

from benchmark.parse import FPGA_SUFFIX, parse_records_from_json
from benchmark.version import describe_version


@beartype
def main() -> int:
    """
    Entry point: `python -m benchmark.report`.
    """
    parser = argparse.ArgumentParser(description="Generate report from benchmarks")

    parser.add_argument(
        "input",
        type=Path,
        help="JSON input file",
    )

    mk_default_output = "./benchmark/README.md"
    parser.add_argument(
        "--output",
        type=Path,
        default=mk_default_output,
        help=f"Markdown output file for summary table (default: {mk_default_output})",
    )

    args = parser.parse_args()

    return _generate_report(args.input, args.output)


# Built from `benchmark/data/` and deployed by `pages.yml`.
WEBSITE = "https://myrtlesoftware.github.io/vollo-model-zoo/"


@beartype
def _generate_report(input: Path, output: Path) -> int:
    """
    Generate a markdown report of one benchmark JSON file.
    """
    records = parse_records_from_json(input)

    assert records, "No valid benchmark results found."

    versions = [x["version"] for x in records]

    assert all(v == versions[0] for v in versions), (
        "Multiple versions found in input JSON"
    )

    def key_func(x):
        return (x["config"], x["model"])

    records.sort(key=key_func, reverse=True)

    with open(output, "w") as f:

        def write(x):
            print(x, file=f)

        # Format as markdown
        write(f"# Vollo Model Zoo Benchmarks ({describe_version(versions[0])})")
        write("")
        write("Compute latency for an approximately 1-million parameter model.")
        write("")
<<<<<<< HEAD:benchmark/report.py
        write(
            "Note: These latencies are from a (near cycle-accurate) software "
            "model but without IO (non-negligible for some models)"
        )
        write("")
        write(
            f"Every size of every model, over every version benchmarked, is "
            f"plotted on the [benchmark website]({WEBSITE})."
        )
=======
        on_card = [x["config"].endswith(FPGA_SUFFIX) for x in records]
        if all(on_card):
            write(
                "Note: These latencies are measured on a card, so they include "
                "host<->accelerator IO"
            )
        else:
            write(
                "Note: These latencies are from a (near cycle-accurate) software "
                "model but without IO (non-negligible for some models)"
            )
            if any(on_card):
                write("")
                write(
                    f"Except the `*{FPGA_SUFFIX}` configurations: those latencies "
                    "are measured on a card, so they include host<->accelerator IO"
                )
>>>>>>> bc4afaf (Address review: share VM results logic, trim CLI, differentiate card results):vollo_model_zoo/report.py

        for config, config_group in groupby(records, key=lambda x: x["config"]):
            write("")
            write(f"## Configuration: {config}")
            write("")
            write("| Model | Latency (us) | Latency contiguous (us)  | Metadata |")
            write("| ----- | ------------ | ------------------------ | -------- |")

            for model, group in groupby(config_group, key=lambda x: x["model"]):
                # The one closest to 1-mil parameters
                chosen = min(group, key=lambda x: abs(x["param_count"] - 1_000_000))

                # A card result's latency is None where its run failed.
                l1 = _latency(chosen["latency_spaced"])
                l2 = _latency(chosen["latency_contiguous"])
                mt = chosen["meta"]

                print(f"| {model} | {l1} | {l2} | {mt} |", file=f)

    return 0


@beartype
def _latency(microseconds: Optional[float]) -> str:
    return "-" if microseconds is None else f"{microseconds:.2f}"


if __name__ == "__main__":
    sys.exit(main())
