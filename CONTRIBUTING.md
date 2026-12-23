# Contributing

## Repo structure

We follow the Hugging Face model, each example model should be self-contained
in a single file. This enables the easiest copy-paste reproducibility for users
and (more importantly) makes it easier to understand a model without jumping
between files in an editor. Hence, each model file should not directly import
any `vollo_model_zoo` components: it runs by itself with `uv run <file>.py`,
which installs just the PyPI packages listed in its header.

### File structure

A model file is `vollo_model_zoo/models/<name>.py`, and `<name>` is what
`uv run zoo <name>` runs. [`mlp.py`](./vollo_model_zoo/models/mlp.py) is the
minimal example. Top to bottom, a file has:

1. The `# /// script` header, the same in every file.
2. The model: plain PyTorch, with `@beartype` on the constructor, tensor
   shapes in `forward`'s docstring and `_`-prefixed helper modules.
3. `instance(<hyperparameters>, config)`, which builds one size and returns the
   model, an example input `x`, the input's `time_axis` (or `None` if the model
   doesn't stream) and the `meta` shown in the results table.
4. `SIZES`, the sizes to sweep (see below).
5. The `__main__` block, copied verbatim from `mlp.py`.

A file holding several models compiled into one program returns
`dict(entries=[...])` from `instance` and copies its `__main__` block from
[`rnnt.py`](./vollo_model_zoo/models/rnnt.py) instead.

## Model sizes

Each model file lists the sizes the zoo sweeps in a top-level `SIZES`, one
`dict` of `instance` arguments per size:

```python
SIZES = [
    dict(hidden_size=256, fp8_weights=False),
    dict(hidden_size=512, fp8_weights=True, _features=["fp8"]),
]
```

`SIZES` must be plain data (literals, arithmetic, comprehensions, `dict`,
`list`, `range` and `tuple`), because tools read it from the file's source
without importing it: `uv run python -m vollo_model_zoo.catalog` lists every
model's sizes as JSON.

- A size is named after its arguments in the order they are written (e.g.
  `hidden_size512-fp8_weightsTrue`), so reordering or adding an argument
  renames it.
- Keys starting with `_` are not arguments, but say when the size is swept:
  - `_features`: the compiler features the config must provide, e.g. `["fp8"]`
    for a size using fp8 weights; a config that lacks them doesn't run the
    size;
  - `_experimental="why"`: the size is swept only with `zoo --experimental`,
    and is left out of the benchmarks.

A model that isn't yet supported sets a top-level `EXPERIMENTAL = "why"`, which
`zoo` asks for `--experimental` to run. It is still benchmarked.

Every model must have a size ~1M parameters, the size the
[benchmarks](./benchmark/README.md) compare models at.

## Adding a model

Besides the model file:

- Add a row to the table in [`README.md`](./README.md) and a section describing
  the architecture and what the file shows about Vollo, in the table's order.
- If the model has a reference implementation, add a test that the zoo's model
  computes the same and loads its weights, like
  [`test_gru.py`](./tests/models/test_gru.py).
- Bump the version (see [Versioning](#versioning)).

## Development dependencies

You need [`uv`](https://docs.astral.sh/uv/), plus `ninja` and a C++ compiler
for the tests. With nix, `nix develop` (or direnv, via the `.envrc`) provides
uv and ninja; the compiler is your system's.

The test, lint and benchmark tooling are dependency groups that `uv run`
doesn't install by default, so that `uv run zoo` stays lean for users. With
direnv, the `.envrc` installs every group; otherwise, once:

```fish
uv sync --all-groups
```

## Pre-commit Hooks

We use `pre-commit` to ensure code quality and consistency. The hooks include:

- `ruff check`: Lints Python code, including import order.
- `ruff format`: Formats Python code.
- `deptry`: Checks that every import is of a declared dependency, and that
  what `zoo` runs imports only `[project] dependencies`.
- `md-dead-link-check`: Checks the links in markdown files, to files and
  headings in the repo and to the web.
- `rumdl`: Lints and formats markdown.
- `codespell`: Catches typos in all text files.

To install the pre-commit hooks, run:

```fish
uv run pre-commit install
```

The hooks will then run automatically on every commit. You can also run them
manually on all files:

```fish
uv run pre-commit run --all-files
```

## Testing

With the dependency groups installed (see above), run the tests with:

```fish
uv run pytest
```

Most of the time goes on compiling every model across configs, so pick out
your model while iterating:

```fish
uv run pytest -k "test_models and mlp"
```

Some test require a GPU and are skipped if one is not present.

## The Vollo SDK version

`uv.lock` pins the `vollo-compiler` / `vollo-torch` the zoo is developed,
tested and benchmarked against. A weekly workflow moves the lock to each new
release, so writing a model against the current compiler is the expected thing
to do.

`pyproject.toml` also gives every dependency, the SDK included, a minimum
version, and CI runs the tests at those minimums too. If your model needs
something newer, raise the floor in the same PR: `vollo-compiler` and
`vollo-torch` together, with the `uv.lock` re-lock.

If you need to compile against a different SDK (an unreleased build, or an
older release), point uv at a directory of wheels rather than editing the
dependency; see the recipes in [AGENTS.md](./AGENTS.md).

## Running on an FPGA

To measure on FPGA hardware instead of the VM, install the SDK's compiler once,
from bash or zsh:

```bash
uv sync --group benchmarks
source <sdk>/setup.sh
uv pip install $VOLLO_SDK/python/*.whl
```

then run with `--no-sync`, so uv keeps the SDK's compiler:

```bash
uv run --no-sync zoo mlp --fpga
uv run --no-sync python -m benchmark.benchmark --fpga
```

See the [README](./README.md#other-utilities) for more.

## Versioning

The [benchmarks](https://myrtlesoftware.github.io/vollo-model-zoo/) are
re-measured automatically, on the VM and on FPGA hardware, and each run is identified
by the Vollo SDK version _and_ the version of this repo. A combination already
on file is not measured again:

```text
benchmark/data/vollo_28.1.0+zoo.0.2.0.json
                     ^ SDK       ^ zoo, from `[project] version` in pyproject.toml
```

So if your change moves a latency — a model file, its size sweep, or the `vm.py`
harness they are all compiled with — **bump `version` in `pyproject.toml` in the
same PR**, and commit the `uv.lock` re-lock that comes with it (`uv lock`; CI
fails without it).

Changes that cannot move a latency (documentation, tests, the plotting and
reporting tooling) don't need a bump.

## Pull requests

CI runs [`ci/test.sh`](./ci/test.sh) on Myrtle's own hardware. It runs for a PR
into `main` that isn't a draft, so open a PR as a draft
(`gh pr create --draft`) and mark it ready when it is. A PR above the bottom of
a stack runs once it targets `main`. A maintainer merges it with the
`ready-for-merge` label.

CI never runs a fork's code. To test a PR from a fork, a maintainer reviews it,
pushes it to a branch of this repo and opens a PR from there.
