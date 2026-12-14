"""
Build the benchmark website: `benchmark/site/` plus a `data.json` gathered
from every benchmark file, which the page plots in the browser.

The website is built and deployed to GitHub Pages by `pages.yml`, so nothing
it generates is committed.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import plotly
from beartype import beartype
from packaging.version import parse as parse_version

from benchmark.parse import parse_records_from_json
from vollo_model_zoo.version import VM, describe_version

_PAGE = Path(__file__).parent / "site"
# The plotly.js that the Python package ships, so `uv.lock` pins the page's
# Plotly and the page loads nothing from another site.
_PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"


@beartype
def main() -> int:
    """
    Entry point: `python -m benchmark.site`.
    """
    parser = argparse.ArgumentParser(description="Build the benchmark website")
    parser.add_argument("inputs", nargs="+", type=Path, help="JSON input file(s)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("_site"),
        help="Directory to write the website to (default: _site)",
    )
    args = parser.parse_args()

    # The VM's only: the page can't yet tell card results apart.
    records = [
        r for f in args.inputs for r in parse_records_from_json(f) if r["kind"] == VM
    ]
    if not records:
        print("No valid benchmark results found.")
        return 1

    shutil.copytree(_PAGE, args.output, dirs_exist_ok=True)
    shutil.copy(_PLOTLY_JS, args.output / "plotly.min.js")
    with open(args.output / "data.json", "w") as f:
        json.dump(site_data(records), f, separators=(",", ":"))

    print(f"Wrote the benchmark website to '{args.output}'.")
    return 0


@beartype
def site_data(records: list[dict]) -> dict:
    """
    The records as the page plots them: for each model and config, one series
    per size (`meta`), each listing the versions it was measured in.

    Versions are ordered with `packaging.version.parse` (see `version.py`),
    not as strings, and the page plots against that order: a size first
    measured in a later version must not move that version to the front.
    """
    versions = sorted({r["version"] for r in records}, key=parse_version)
    order = {v: i for i, v in enumerate(versions)}

    models: dict = {}
    for r in sorted(records, key=lambda r: order[r["version"]]):
        sizes = models.setdefault(r["model"], {}).setdefault(r["config"], {})
        series = sizes.setdefault(
            r["meta"], dict(meta=r["meta"], version=[], spaced=[], contiguous=[])
        )
        series["version"].append(r["version"])
        series["spaced"].append(r["latency_spaced"])
        series["contiguous"].append(r["latency_contiguous"])
        series["param_count"] = r["param_count"]  # the latest measurement's

    return dict(
        versions=versions,
        latest=describe_version(versions[-1]),
        models={
            model: {config: list(sizes.values()) for config, sizes in configs.items()}
            for model, configs in sorted(models.items())
        },
    )


if __name__ == "__main__":
    sys.exit(main())
