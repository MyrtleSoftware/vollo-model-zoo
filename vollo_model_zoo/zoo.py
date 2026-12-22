import argparse
import json
import shutil
import sys
from collections.abc import Iterable

from beartype import beartype
from tabulate import tabulate

from vollo_model_zoo import catalog, fpga, vm
from vollo_model_zoo.version import HW, VM, benchmark_version, describe_version
from vollo_model_zoo.vm import (
    CONFIGS,
    DEFAULT_CONFIG,
    get_results,
    to_dict,
)


@beartype
def make_type(choices: list[str]):
    @beartype
    def find_choice(choice: str) -> str:
        for key, item in enumerate([choice.lower() for choice in choices]):
            if choice.lower() == item:
                return choices[key]
        return choice

    return find_choice


@beartype
def main() -> int:
    """
    Entry point for 'zoo' command. Supports running a specific model.
    """
    available_models = catalog.models()

    parser = argparse.ArgumentParser(
        description="Run (compute) latency simulations for Vollo models"
    )

    parser.add_argument(
        "model",
        type=make_type(available_models),
        choices=available_models,
        help="Model to run",
    )

    parser.add_argument(
        "--config",
        type=str,
        choices=list(CONFIGS.keys()),
        default=None,
        help=f"Hardware configuration (FPGA) to simulate (default: {DEFAULT_CONFIG};"
        " with --fpga, the card's, detected from it)",
    )

    output = parser.add_mutually_exclusive_group()

    output.add_argument(
        "-j",
        "--json",
        action="store_true",
        help="Output results in JSON format",
    )

    output.add_argument(
        "--markdown",
        action="store_true",
        help="Print the table as markdown, to paste into an issue or PR",
    )

    parser.add_argument(
        "--experimental",
        action="store_true",
        help="Allow running experimental models, and sweep experimental sizes",
    )

    parser.add_argument(
        "--fpga",
        action="store_true",
        help="Run on a Vollo card instead of the VM, with the sourced SDK's "
        "compiler ($VOLLO_SDK)",
    )

    fpga.add_card_arguments(parser, config=False)

    args = parser.parse_args()

    if not check_experimental(args.model, args.experimental):
        return 1
    vm.sweep_experimental = args.experimental

    if args.fpga:
        return run_on_card(args.model, args)
    config = args.config if args.config is not None else DEFAULT_CONFIG
    return run_model(args.model, config, args.json, args.markdown)


@beartype
def check_experimental(model: str, experimental: bool) -> bool:
    """
    Check if the requested model is experimental, and return whether the run is allowed
    """
    reason = catalog.experimental(model)
    if reason is None:
        return True

    print(f"Note: the '{model}' model is experimental (requires --experimental):")
    print(f"{reason}.")
    if not experimental:
        print(f"If you are interested in {model} please contact Myrtle to find out")
        print("about upcoming improvements")
        return False

    return True


@beartype
def run_model(model: str, config: str, use_json: bool, markdown: bool = False) -> int:
    # This is a generator
    results = get_results(model, config)

    if use_json:
        entries = [to_dict(r) for r in results]
        print(json.dumps({benchmark_version(): {model: {config: {VM: entries}}}}))
        return 0

    print_table(
        (to_dict(r) for r in results),
        title=f"VM results for model '{model}' with {config} config:",
        latency="compute latency (us)",
        note="Note: These latencies are from a (near cycle-accurate) software model but without IO (non-negligible for some models)",
        markdown=markdown,
    )
    return 0


@beartype
def run_on_card(model: str, args: argparse.Namespace) -> int:
    """
    `zoo <model> --fpga`: `run_model`'s output, with the FPGA's latencies.
    """
    try:
        config, hw_config, card = fpga.setup(args)
    except fpga.SetupError as e:
        print(f"error: {e}", file=sys.stderr)
        return fpga.SETUP_ERROR
    results = fpga.get_results(model, config, hw_config, card)

    if args.json:
        entries = list(results)
        print(json.dumps({benchmark_version(): {model: {config: {HW: entries}}}}))
        return 0

    print_table(
        results,
        title=f"Hardware results for model '{model}' on a {config} FPGA:",
        latency="latency (us)",
        note="Note: These p99 latencies are measured on FPGA hardware, so they "
        "include host<->accelerator IO",
        markdown=args.markdown,
    )
    return 0


@beartype
def print_table(
    entries: Iterable[dict], *, title: str, latency: str, note: str, markdown: bool
) -> None:
    """
    The table of a model's `Ok` entries (as `to_dict` writes them), one row per
    size, drawn as they come; other entries are left out. A null latency (a run
    on hardware that failed) is a blank cell.
    """
    print(f"{title}")
    print(f"{describe_version(benchmark_version())}\n")

    tablefmt = "pipe" if markdown else "simple"

    # On a terminal the table is redrawn as each size compiles, so the first
    # rows show before the sweep ends. A row can widen a column, hence
    # redrawing the whole table rather than adding a line. Elsewhere (a pipe,
    # a file) it is printed once, complete.
    #
    # `drawn` is how many lines of the terminal the table takes, to move the
    # cursor back up over. A line wider than the terminal wraps onto several.
    live = sys.stdout.isatty()
    drawn = 0
    shown = None

    rows = []
    table = tabulate(rows, headers="keys", tablefmt=tablefmt, floatfmt=".2f")
    for entry in entries:
        if "Ok" not in entry:
            continue
        ok = entry["Ok"]
        meta = {k: v for k, v in (ok["meta"] or {}).items() if not k.startswith("_")}
        spaced, contiguous = ok["latency_spaced"], ok["latency_contiguous"]
        rows.append(
            {
                "params (M)": ok["param_count"] / 1e6,
                "compute cycles": ok["cycle_count"],
                latency: spaced and spaced["microseconds"],
                "contiguous latency (us)": contiguous and contiguous["microseconds"],
                **meta,
            }
        )
        table = tabulate(rows, headers="keys", tablefmt=tablefmt, floatfmt=".2f")

        columns, lines = shutil.get_terminal_size()
        height = sum(max(1, -(-len(line) // columns)) for line in table.splitlines())
        # The cursor can't move back up past the top of the terminal, so a
        # table taller than it waits for the end, like a pipe.
        live = live and height < lines
        if live:
            if drawn:
                # Up to the table's first line, and clear from there down.
                sys.stdout.write(f"\x1b[{drawn}F\x1b[J")
            print(table, flush=True)
            drawn = height
            shown = table

    if shown != table:
        if drawn:
            sys.stdout.write(f"\x1b[{drawn}F\x1b[J")
        print(table)

    print(f"\n{note}")

    print(
        "\nTip: use --markdown for a markdown table, or -j/--json for machine-readable output."
    )


if __name__ == "__main__":
    sys.exit(main())
