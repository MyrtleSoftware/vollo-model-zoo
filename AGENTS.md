# AGENTS.md — Vollo Model Zoo (VMZ)

Guidance for AI agents (and humans) working in this repo.

## What this repo is

**Self-contained PyTorch example models** that compile with the
[Vollo SDK](https://vollo.myrtle.ai/latest/installation.html) for low-latency
FPGA inference. Each model is a reference implementation _plus_ size
configurations whose compute latency is measured on Vollo's VM. Compiler + VM
only — no FPGA, no `vollo-rt`, no `.vollo` artifacts.

Two audiences constrain every change:

- **customers** copy-paste a single model file or run `uv run zoo <model>`, so
  files must stand alone.
- **Myrtle devs** add and tune models, and re-run the zoo against unreleased
  SDKs to catch regressions and exploit new compiler features.

## Setup and commands

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.13 (`.python-version`),
plus `ninja` and a C++ compiler for `tests/test_approx.py`'s extension. `uv run`
bootstraps the venv from `uv.lock` — never `pip install` into it by hand.

`[project] dependencies` is only what `zoo` needs, and no dependency group is
installed by default, so a customer's `uv run zoo` stays lean. Everything else
is a group: `test` (pytest, FLA), `dev` (pre-commit, ruff, ty) and `benchmarks`
(what `benchmark`/`plot`/`report` import). `.envrc` syncs all of them
(`layout uv --all-groups`); without direnv, run `uv sync --all-groups` once. A
plain `uv run` never uninstalls a group, but a plain `uv sync` does.

```fish
uv run zoo <model>                 # latency table for one model (default config: V80)
uv run zoo <model> --config V80LL  # pick a hardware config
uv run zoo <model> --markdown      # the table as markdown, to paste into an issue/PR
uv run zoo <model> -j              # machine-readable JSON
uv run zoo --help                  # list all models + configs
uv run zoo moe --experimental      # experimental models need this flag

uv run pytest                      # full suite; slow — dominated by model x config
uv run pytest -k "test_models and mamba2"   # scope it while iterating
uv run pytest tests/test_gru.py

uv run pre-commit install          # once; hooks = ruff check, ruff format, codespell
uv run pre-commit run --all-files  # lint
```

A model file also runs by itself, outside the repo too: `uv run <file>.py`
installs only the PyPI packages in its
[inline script metadata](https://docs.astral.sh/uv/guides/scripts/) header, and
its `__main__` block prints each size's VM estimate on a V80. That env is
resolved fresh rather than from `uv.lock`; `uv run python <file>.py` uses the
project's instead.

`ci.yml` runs `uv lock --check`, `pre-commit run --all-files`, then `pytest -x`
against `uv.lock`, and `pytest -x` again with every direct dependency at its
floor (see [Minimum versions](#minimum-versions)), as the checks `ci (locked)`
and `ci (minimum)`.

- The `-x` means a red CI reports only the _first_ failure — never read
  "everything else passed" into it; re-run locally without `-x`.
- `uv lock --check` fails when `pyproject.toml` was committed without its
  `uv.lock` hunk (usually a zoo version bump, recorded in both). Every other uv
  command re-locks silently, so this is the only thing that catches it. Fix with
  `uv lock` and commit the result.

## Running against a different Vollo SDK

`vollo-compiler` / `vollo-torch` come from PyPI, pinned by `uv.lock` — the
version the zoo is written and benchmarked against. `pyproject.toml` gives the
oldest release it is also tested on (see [Minimum versions](#minimum-versions)).
To try any other SDK, get a wheel directory from a released `.run` bundle
([releases](https://github.com/MyrtleSoftware/vollo-sdk/releases)):

```fish
./vollo-sdk-<version>.run --target <dir> --noexec --accept
```

or build an unreleased SDK from a myrtlepkgs checkout (Myrtle devs):

```fish
nix-build ~/myrtlepkgs -A vollo2.release.vollo-sdk-release --out-link /tmp/vollo-sdk-release
```

Either tree holds:

- `python/` — the `vollo_compiler` / `vollo_torch` wheels this repo needs, plus
  an unused `vollo_rt`.
- `CHANGELOG.md` — first stop when a latency or compile behaviour changes.
- `docs/mdbook/src/*.md` — that build's docs.

Install from it:

```fish
set -x SDK /tmp/vollo-sdk-release/vollo-sdk-29.0.0   # adjust path and version

uv pip install --find-links $SDK/python \
  --reinstall-package vollo-compiler --reinstall-package vollo-torch \
  vollo-compiler==29.0.0 vollo-torch==29.0.0

uv run --no-sync zoo mlp
uv run --no-sync pytest -k "test_models and mlp"

uv run --no-sync python -c "import importlib.metadata as m; print(m.version('vollo-compiler'))"
```

Two things there are load-bearing:

- **`--no-sync`**: a plain `uv run` re-syncs from `uv.lock` and silently
  reinstalls the pinned version, so results would come from the old compiler with
  no warning. Hence the last line, to confirm what you measured.
- **The `==<version>` pin**: `UV_FIND_LINKS` / `--find-links` are _additive_ to
  PyPI, so an unpinned re-resolve still prefers the newest PyPI release over the
  wheels you pointed at.

### How CI does it instead

`update_benchmarks.yml` needs none of that, because released wheels are on PyPI:
it moves the lock (`uv lock --upgrade-package vollo-compiler --upgrade-package
vollo-torch`) and lets a normal `uv sync --group benchmarks` follow.

- The **lock file is part of the PR**, so merging it is what gives `uv run zoo`
  users the new compiler — and `ci.yml` runs the suite against the new SDK on
  that PR, so a red run there is the regression signal.
- A PR appears for either of two independent reasons: a new SDK on PyPI (the
  lock moves) or a zoo version bump (the benchmark file name is new). The
  benchmark run is gated on the file name, so a lock-only PR carries no numbers.
- The weekly workflow never touches the floors in `pyproject.toml`: it moves the
  lock, and the minimum CI leg ignores the lock's direct versions, so a
  lock-only PR leaves that leg's result as it was.

### Minimum versions

Every direct dependency in `pyproject.toml`, the Vollo SDK included, has a
`>=` floor, and `ci.yml`'s `minimum` leg runs the suite with all of them at
it, reproduce locally:

```fish
set -x UV_RESOLUTION lowest-direct
uv lock && uv sync --all-groups && uv run pytest
```

- **Raise a floor in the PR that needs it** — a model using a compiler feature
  from a newer SDK, say. Raise `vollo-compiler` and `vollo-torch` together.
- Every dependency needs a floor, not just Vollo's
- Floors are a support claim: the benchmarks only ever measure the locked SDK.
  Changing a floor alone needs no zoo version bump, but commit its `uv.lock`
  re-lock.

## Bump the zoo version when you change what is measured

A latency is a function of the compiler _and_ the zoo code, so a run is
identified by both, as a PEP 440 version `<vollo>+zoo.<zoo>`
(`vollo_model_zoo/version.py`) — the JSON filename and its top-level key:

```text
benchmarks/vollo_28.1.0+zoo.0.2.0.json   # {"28.1.0+zoo.0.2.0": {model: {config: [...]}}}
```

**The zoo version is `[project] version` in `pyproject.toml`, and nothing bumps
it for you** — `update_benchmarks.yml` skips when that filename exists, so an
unbumped version means your change is never measured. A minor bump; the number
carries no compatibility promise.

- **Bump** for any change under `models/` that moves a number (architecture, a
  size in `SIZES`, a constructor default), or to `vm.py`, which sets the compile
  options every model is measured with. Commit the `uv.lock` re-lock with it.
- **Don't** for README prose, tests or the reporting tooling — that spends a
  benchmark run reproducing numbers we have.
- **Don't** for the weekly SDK lock bump: the SDK version is already the other
  half of the identity.

Only the latest SDK is re-measured, so a new point lands beside the old ones
rather than replacing them.

## Layout

```text
vollo_model_zoo/
  models/*.py     one file per model — the actual content of the zoo
  vm.py           compile + measure harness (vollo_info, CONFIGS, Result types)
  catalog.py      every model's SIZES as data, without importing torch; builds one size
  zoo.py          `zoo` CLI: run one model, print a table (`--markdown`) or JSON
  benchmark.py \
  parse.py       | CI latency-history tooling feeding benchmarks/ and plots/;
  plot.py        | generated by the weekly workflow, not part of model
  report.py    /  development.
  fpga.py         `python -m vollo_model_zoo.fpga {compile,collect,config}`: the
                  hardware path of scripts/fpga-benchmark.sh
  version.py      what identifies a benchmark run (see above)
benchmarks/, plots/  generated latency history; do not hand-edit
scripts/          fpga-benchmark.sh — run the zoo on a Vollo card
.github/workflows ci.yml (lock check + lint + tests, locked and minimum), update_benchmarks.yml (weekly PR)
```

## The model file contract

**We follow the Hugging Face single-file model style** (see `CONTRIBUTING.md`).
Each file must be self-contained, copy-pasteable, and must not import
`vollo_model_zoo` at all. Hard rule — it is what makes the zoo useful to
customers, and `test_catalog.py` checks it. `nano-llm.py` is the one exception,
building on its sibling `mamba2.py`. `mlp.py` is the minimal example,
`mamba2.py` the involved one:

```python
# /// script                     # PEP 723: what `uv run <file>` installs
# requires-python = ">=3.13"
# dependencies = ["beartype", "tabulate", "torch", "vollo-compiler", "vollo-torch"]
# ///

class MyModel(nn.Module):        # public, plain PyTorch, @beartype'd __init__
    ...                          # helper submodules are _private

@beartype
def instance(<hyperparams>, config: vollo_compiler.Config) -> dict:  # one size, as vollo_info's arguments
    input = torch.randn(...)                    # a representative single-batch input
    model = MyModel(...)
    return dict(
        model=model, x=input,
        time_axis=<int | None>,
        meta=dict(...),        # hyperparams shown in the CLI table / benchmark metadata
    )

SIZES = [dict(...), dict(...)]                 # size sweep, smallest first; plain data

if __name__ == "__main__":       # standalone only; the zoo never runs this
    ...                          # mlp.py's (rnnt.py's for multi-model), verbatim; tested
```

Discovery is by filename: `catalog.models()` lists `models/*.py` not starting
with `__`, and `vm.get_results()` `importlib`-imports it and compiles each size
`vm.sweep(SIZES, config)` allows, as built by `instance`. Hence:

- The **filename is the CLI model name** (`mlp-res-rms.py` → `uv run zoo mlp-res-rms`).
- `instance` gets the config as a `vollo_compiler.Config`, so a file can read
  e.g. `config.num_cores` (`mamba2.py`, `swa.py`) without the zoo's `CONFIGS`.
- The `__main__` block is a copy of the zoo's compile path, not a call into it:
  keep it to the plain compiler API, and in step with `vm.vollo_info`'s options.
- Hyphenated files are importable only via `importlib.import_module`, which tests
  must use for them.

`SIZES` is **data**: `catalog.py` reads it from the file's source without
importing it, so tools can list every size without torch or the SDK
(`uv run python -m vollo_model_zoo.catalog` prints them all as JSON) and then build one
at a time with `catalog.build(model, name, config)`. So:

- `SIZES` is one top-level assignment of literals, arithmetic and comprehensions
  (`[128] * 3`, `32 * 6 * 4`). It may call `dict`, `list`, `range` and `tuple`,
  but use nothing defined in the file, which is why `mlp-res-rms.py` spells out
  its activations.
- A size's name comes from its arguments in the order they are written
  (`num_layers2-hidden_features512`), so changing an argument, reordering them
  or spelling out a default renames the size for anything that tracks it by
  name.
- What a size needs is part of its data, as `_`-prefixed keys that `sweep`
  drops from `instance`'s arguments: `_features=["fp8"]` (`rnnt.py`) for what
  the config must provide, and `_experimental="why"` (`nano-llm.py`) for a size
  swept only on request. The zoo filters sizes on nothing else, so the catalog
  lists exactly what it runs.
- A model that isn't yet supported says why in a top-level
  `EXPERIMENTAL = "..."` (`moe.py`), also plain data, and `zoo` runs it only
  with `--experimental`. See `catalog.py` for how that differs from an
  experimental size.
- Tools outside the zoo may use only `catalog.listing()` (which
  `python -m vollo_model_zoo.catalog` prints) and `catalog.build`; keep those
  stable. The rest of `catalog.py` is the zoo's own. `build`'s `config` is a
  zoo config's name or a `vollo_compiler.Config`; `fpga.py` passes the card's
  hw config, so a size is shaped for the cores it is compiled for.
- A multi-model file's `instance` returns `dict(entries=[...])`, the arguments
  of `vollo_multi_model_info`, which the zoo calls instead (`rnnt.py`); each
  entry is a plain dict of `vm.MultiModelEntry`'s fields.

`tests/test_models.py` enforces on every model:

- At least one yielded `Ok` result. The one exception: a smaller board on
  which every size hits the activation-function limit `vm._too_small`
  converts is skipped.
- A sweep monotonic in `param_count` **or** `latency_spaced` — order `SIZES`
  accordingly. A multi-model file's entries are each checked as a sweep of
  their own.
- At least one configuration in **0.95M–1.05M parameters**, the "baseline" size
  models are compared at. Show the arithmetic in a comment, as `lstm.py` does.
  A multi-model entry's `param_count` is its own model's, shared modules
  included, so one entry must be in that range (`rnnt.py`'s encoder).
- No `AllocationError`/`SaveError` on the `V80` or `V80LL` configs. Not
  fitting the smaller boards (`IA-420f`, etc.) is tolerated and omitted.
- **A `ValueError` fails on _every_ config**, small boards included (the `case _`
  arm re-raises). `vollo_info` returns it as a value like the allocation errors,
  but unlike "too big" it is never tolerated.

## Vollo's execution model

> **The SDK docs are the authority; this is a map, not a copy.** Op support, the
> data-dimension algebra and latencies all change between releases, so this file
> says _which page answers a question_ and keeps only repo-specific detail. Never
> paste a support table or latency figure back in — a stale copy gets trusted.
> If this file contradicts the SDK docs, fix this file.

### Streaming

`vollo_info(..., time_axis=N)` runs `nnir.streaming_transform(N)`, turning a
model written over a whole sequence into a **stateful program consuming one
timestep per inference**. Pass the axis of `input` that is time; every zoo model
does this, so use them to place a new one:

- `1` for `[B, T, F]`: `slp`, `mlp`, `mlp-res-rms`, `lstm`, `ffn-swiglu`, `moe`
- `2` for conv models with `[B, C, T]`: `cnn`, `tcn`, `wavenet`, `mobilenet`
- `0` for `[T, D]` step-style models: `gru`, `ssm`, `mamba1`, `mamba2`, `swa`
- `None` for genuinely non-streaming models: `resmlp`, which annotates why

Two `vollo_torch` building blocks make a model streaming-transformable
([example-2-cnn](https://vollo.myrtle.ai/latest/example-2-cnn.html),
[example-3-lstm](https://vollo.myrtle.ai/latest/example-3-lstm.html) are the
canonical write-ups):

- **`PaddedConv1d`** replaces `torch.nn.Conv1d`, which the streaming transform
  cannot handle. It wants time rightmost — hence the `transpose` sandwiches in
  `mamba1.py` / `mamba2.py`.
- **`Scan`** wraps a `step` module the compiler recognises as a repeated
  application (`gru`, `ssm`, `mamba1`, `mamba2`). Zoo convention: initial state is
  an `nn.Buffer(..., persistent=False)` so `.to()` works without polluting the
  state dict; multiple inputs/states go in as lists (`mamba2.py`).
  `torch.nn.LSTM` is supported natively and needs no `Scan`.

### The data dimension (the `!` in shape comments)

Vollo's compute units operate on contiguous vectors, so every activation tensor
has exactly one **data dimension**; weights have none. A compile that fails on a
shape usually failed here — read
[data-dimension](https://vollo.myrtle.ai/latest/data-dimension.html), organised
per-op, rather than guessing. Matmul contraction and reshape bite zoo models
most often and both have worked examples there.

The `[a b! c]` notation marking `b` as the data dimension is the docs' own; the
repo convention is carrying it into shape comments on every intermediate
(`mamba2.py`). Keep that up in shape-juggling code — it is the fastest way to see
why a compile failed.

`allow_dynamic_weights=True` unlocks the matmul cases the default contraction
rule rejects, which is why the scan-based (`gru`, `ssm`, `mamba2`, `swa`) and
large-linear (`resmlp`) models set it — `swa` is the clearest case, since
without it both of its attention matmuls fail as "dynamic MatMul detected". The docs call it advanced, with
"non-obvious performance characteristics" that _potentially_ cost latency and
tensor RAM — so reach for it when a matmul won't compile, not to make one faster.

### Precision

Default compute is **bf16**, with wider accumulation inside dot products. One
authoritative page each:

- **Which ops can run in fp32** — the "Fp32 Support" column of
  [supported-models](https://vollo.myrtle.ai/latest/supported-models.html). Check
  every time; the set grows per release.
- **How to apply it** —
  [example-4-mixed-precision](https://vollo.myrtle.ai/latest/example-4-mixed-precision.html).

What that means here:

- `vollo_torch.Fp32Activations()` keeps recurrent state accurate over long
  sequences (`gru.py`'s `fp32`, `mamba2.py`'s `ssm_fp32`). Zoo convention: expose
  it as a constructor flag and sweep both settings in `SIZES`, so the latency
  cost is visible in the table.
- `vollo_torch.Fp8Weights()` halves weight storage on the Versal boards.
- Inputs/outputs are bf16 unless `to_nnir` gets `inputs_precisions` /
  `outputs_precisions` — `vollo_fn` in `tests/test_approx.py` is the one place
  here that does.
- `gru.py` shows an accuracy trick (`sigmoid(-z)` over `1 - sigmoid(z)`);
  `tests/test_approx.py` builds higher-precision primitives (Newton–Raphson
  reciprocal) and measures their bit accuracy. Both repo-grown.

### Cost model

- Configs are `<cores>×<block size>`: `c6b32` (V80, V80LL, IA-420f, NT400D11) is
  6 cores of block size 32, `c3b64` (IA-840f) 3 of 64 — `Config.num_cores` and
  `.block_size` confirm it. Work rounds up to whole blocks: a 385-feature MLP
  costs the same as 400 and ~4.5% more cycles than 384, hence sweeps using sizes
  like `32 * 6 * 4`.
- The VM is a **near cycle-accurate** instruction-level simulation modelling
  **no host↔accelerator IO**. The smallest zoo models compile to well under 1 µs
  of compute, so for those **IO dominates end-to-end latency**; get IO figures
  from [benchmark-io](https://vollo.myrtle.ai/latest/benchmark-io.html). Zoo
  numbers are compute-only estimates for comparing models and shapes, never
  end-to-end guarantees — `zoo.py`, `report.py` and `benchmarks/README.md` all
  repeat that caveat in the same wording; keep it consistent.
- Sanity-check a too-good VM estimate against real hardware:
  [benchmark-mlp](https://vollo.myrtle.ai/latest/benchmark-mlp.html) /
  [-cnn](https://vollo.myrtle.ai/latest/benchmark-cnn.html) /
  [-lstm](https://vollo.myrtle.ai/latest/benchmark-lstm.html).
- **Fusing is not always faster**: `ffn-swiglu.py` sweeps `fuse=True/False` to
  show a GPU-style fused gate/value projection _slowing down_ a Vollo program.
  Preserve that kind of pedagogical pairing.
- `quick_compile=True` skips optimization passes to cut compile time (`mamba1`,
  `mamba2`, `swa`); drop it when chasing the last few percent.

## `vm.py` API

- `config_supports(config, feature) -> bool` probes `Config.features`, e.g.
  `"fp8"`, which only the V80 family has. Gate a size needing a feature on it
  with `_features` (`rnnt.py`, `stateless-rnnt.py` do, for their fp8 size): the
  compiler rejects such a model with a bare `RuntimeError` that `vollo_info` does
  _not_ catch, so the size has to be left out rather than reported as an error
  value.
- `runs_on(size, config) -> bool`: whether the config (a zoo config's name, or
  a `vc.Config` such as a card's hw config) provides the size's
  `_features`.
- `in_sweep(size, config) -> bool`: whether a size is swept, i.e. `runs_on`
  allows it and it isn't `_experimental` unless `sweep_experimental` is set
  (see below). `sweep(sizes, config)` yields the sizes it allows, as
  `instance`'s arguments; `fpga.py` checks it against a card's hw config.
- `vollo_info(model, x, *, time_axis, config, meta=None, allow_dynamic_weights=False, quick_compile=False, allow_unserializable=False, boards=1) -> Result`
  calls `model(x)` first (nicer errors), then `prepare_shape` → `to_nnir` →
  optional `streaming_transform` → `to_program` → `pack()`. Returns `Ok` or a
  caught `AllocationError | SaveError | ValueError`: compile failures are
  _values_, so a sweep can report "too big" per size.
- `Ok`: `config`, `param_count`, `cycle_count`, `latency_spaced`,
  `latency_contiguous` (both `Microseconds`), `meta`. `latency_spaced` = isolated
  inferences (`compute_duration_per_inference_us(spaced=True)`);
  `latency_contiguous` = back-to-back. `meta` keys prefixed `_` are hidden from
  the `zoo` table.

Deliberately not exposed (use the compiler API directly): `program.metrics()`,
`ProgramBuilder` for multi-model programs, `generate_state_reset=True`, and
`program.save()` (bar `fpga.py`, below) and `vollo-onnx`.

## Running on an FPGA

`source $VOLLO_SDK/setup.sh && scripts/fpga-benchmark.sh` runs, as the VM
benchmarks do, every model (experimental ones included) at every size but the
`_experimental` ones on a card. **The SDK is the only input**: the zoo config
(V80, IA-420f, ...) is read off the card's hw config by `fpga.py config`, and
`--out` defaults to `<workdir>/results.json`. It never guesses: a card matching
no zoo config (or several) is a setup error, resolved with `--config`. So is
an SDK below the floors in `pyproject.toml` (see
[Minimum versions](#minimum-versions)): its wheels are installed together with
the project's requirements, so uv refuses one the zoo doesn't accept.

It needs `uv`, `make`, `timeout`, `jq` and a C compiler. It uses public SDK
features only: the wheels, `vollo-example` built from `$VOLLO_SDK/example`, and
`vollo-tool read-hw-config`. Options
(`--config`, `--device`, `--skip <model>|<model>-<size>` (repeatable), `--out`,
`--workdir`, `--num-inferences`, `--spacing-ns`) are in the script's header.

- The checkout may be read-only: the project is copied to `<workdir>/zoo` and
  the venv, example build and programs all live in the workdir, which defaults
  to `${XDG_CACHE_HOME:-~/.cache}/vollo-model-zoo/fpga-benchmark`. The script
  deletes and rewrites `zoo/`, `programs/` and `runs/` there, so it refuses a
  non-empty workdir it didn't make (it leaves a `.fpga-benchmark-workdir` marker).
- `vollo_model_zoo/fpga.py` is the exception to "`vm.py` never saves a program":
  its `compile` command compiles each size for the card's hw config (leaving out
  sizes needing a feature the card lacks) and `program.save()`s it; `collect`
  assembles the results JSON. Both use the public API only, so they work
  against released SDKs. `vm.compile_instance` / `vm.program_results` are the
  compile and the results `vollo_info` does, split so a program can be saved.
- Exit codes: `0` no compiled program failed on the card; `1` a compiled
  program failed on the card, i.e. the JSON has a `RunError`; `2` nothing
  compiled; `64` setup error. The JSON is written for 0, 1 and 2.
- `--skip` excludes a model or a size from the run; the zoo keeps no list of
  exclusions of its own. A `--skip` naming no model or size is a setup error,
  so a typo can't silently run something the caller meant to exclude.
- The results JSON has the shape of `benchmarks/*.json`, though its latencies are
  measured on the card, so unlike the VM's they include host↔accelerator IO.
  Hence its config is the zoo's suffixed with `-FPGA` (`V80-FPGA`,
  `parse.FPGA_SUFFIX`), which `plot` and `report` keep apart from the VM's.
  The VM's results are stored under the plain name (`V80`) and labelled `-VM`
  (`parse.VM_SUFFIX`) only when `parse` reads them, so the history in past
  benchmark files stays one series.
  `Ok` adds a `hardware` object (`contiguous` and `spaced` run stats). Failures
  are recorded the way the VM records them (`AllocationError`, `SaveError`,
  `ValueError`), and an entry may also be `{"CompileError": msg}` (any other
  exception compiling with this SDK), `{"RunError": msg}` (both of its runs
  failed on the card; a run whose `vollo-example` output lacks a number
  `collect` reads, or has one that isn't finite and positive, counts as failed)
  or `{"Skipped": reason}` (not run, after an earlier run timed out). When only
  one of the contiguous and spaced runs failed, the entry is still `Ok`:
  that run's latency is `null` and its side of `hardware` is `{"RunError": msg}`.
  Sizes excluded by `--skip` are omitted. The card's hw config is written once,
  next to the results, as `<out without .json>.hw_config.json`.

## Debugging a model: observing the NNIR

Mostly for Myrtle devs. `vollo_info` returns a latency or an error, which is the
wrong granularity when a model won't compile or is mysteriously slow. **Drop
below the harness and print the NNIR** — the compiler's own view of your model.

Note that **`zoo` hides failures**: `run_model` skips every non-`Ok` result, so a
size that fails to compile silently vanishes from the table. Use `-j` to see it
(`{"ValueError": "<message>"}`), or go manual. This runs as-is with
`uv run python <file>`; swap in your model (hyphenated files need
`importlib.import_module`):

```python
import torch, vollo_compiler as vc, vollo_torch as vt
from vollo_model_zoo.models.mlp import MLP

model = MLP(num_layers=2, in_features=64, out_features=64, hidden_features=64)
x = torch.randn(1, 5, 64)

model, _ = vt.fx.prepare_shape(model, x)   # torch.fx trace + shape propagation
nnir = vt.fx.nnir.to_nnir(model)
print(nnir)                                # <-- the whole point
streamed, out_axis = nnir.streaming_transform(1)   # same time_axis as instance returns
print(streamed)                            # <-- diff against the above
program = streamed.to_program(vc.Config.amd_v80_c6b32())
program.pack()                             # AllocationError surfaces here, not earlier
```

`print(nnir)` lists inputs, outputs, and one line per node — node id, the
originating **fx name in parentheses** (your link back to the Python source), the
NNIR op with its constant shapes and precision, then the output shape:

```text
Id(1v2) - (linear) Linear(weight: (64, 64), weight_precision: Bf16, bias: 64, input: Id(0)) - [1, 5, 64]
Id(2v2) - (relu) Clamp(min: 0, max: None, input: Id(1), activation_precision: Bf16) - [1, 5, 64]
```

Use it to:

- **Verify a precision context applied.** Wrapping a region in
  `Fp32Activations()` flips its nodes' `activation_precision` to `F32` and leaves
  the rest `Bf16` — the only reliable check that a `with` block covers the ops you
  meant. A node inside the block that stays `Bf16` has no fp32 support, so read
  the support table rather than arguing with the compiler.
- **Verify the streaming transform.** The time axis should disappear from every
  shape (here `[1, 5, 64]` → `[1, 64]`); a shape keeping its time extent didn't
  stream.
- **See what your PyTorch lowered to.** Ops fuse and rename — `relu` becomes
  `Clamp`, `nn.Linear` becomes `Linear` with the bias inlined. When the data
  dimension complains about an op you didn't write, this is where you find it.

Two caveats:

- The `vN` in `Id(0v2)` is a graph version that changes as the graph is
  transformed (the same node is `Id(0v2)` before the streaming transform,
  `Id(0v9)` after), so diff on structure and shapes, never ids.
- `to_nnir` aggregates unsupported ops into one plain **`ValueError`** (not
  `UnsupportedOperationError`) whose message names them (`unsupported function
  'fft_fft': found 1`) — cross-reference against
  [supported-models](https://vollo.myrtle.ai/latest/supported-models.html). This
  is the error `vollo_info` returns as a value and `test_models.py` re-raises.

Two levels further out:

- **The fx graph**, if `to_nnir` fails before producing anything. After
  `prepare_shape`, `print(model.graph)` shows what it read, and every node carries
  `tensor_meta` (shape, dtype, stride) plus the `vollo_fp32_activations` /
  `vollo_fp8_weights` / `vollo_core_partition` keys the precision contexts set —
  so you can confirm a context reached a node before NNIR exists. Use `.get()`:
  the `output` node has none of the `vollo_*` keys.

  ```python
  for n in model.graph.nodes:
      print(n.op, n.target, n.meta["tensor_meta"].shape, n.meta.get("vollo_fp32_activations"))
  ```

  `vt.fx.save(...)` / `vt.fx.load(...)` archive a traced module — the tidiest way
  to hand someone a repro.

- **`program.metrics()`** for an `AllocationError`. Its `repr` is useless; read
  the named fields, most of which are **per-core lists** (six on `c6b32`, three on
  `c3b64`): `tensor_ram_used` / `tensor_ram_depth`, `weight_store_used` /
  `weight_store_depth`, `num_instrs`, `num_micro_instructions`, `input_bytes`,
  `output_bytes`. `_used` against `_depth` says which store you blew and by how
  much; all the load on core 0 with the rest at zero says the model isn't spread
  across cores.

## Tests

- `test_models.py` — the bulk test: every model × all 5 configs,
  asserting the invariants above. Slow; scope with `-k`.
- `test_catalog.py` — `SIZES` reads the same from source as on import, every
  size has its own name and builds, listing the sizes needs only the standard
  library, and a model file imports nothing from the zoo and runs as a script.
- `test_zoo.py` — `zoo <model> --markdown` prints a markdown table, since its
  output gets pasted into issues and PRs, and `zoo <model>` a plain one.
- `test_gru.py` — numerical equivalence against `torch.nn.GRU`, including the
  **state-dict conversion** from PyTorch layout to the zoo's split-linear layout.
- `test_mamba1.py` / `test_mamba2.py` — equivalence against
  [FLA](https://github.com/fla-org/flash-linear-attention) reference layers, again
  with `convert_state_dict`. Skipped without CUDA (FLA needs triton). The README
  points customers at these as the canonical "how do I load my trained weights
  into the zoo model" example — keep them working.

- `test_fpga.py` — `fpga.py`'s `compile`, `collect` and the card's config
  detection, without a card.

Add an equivalence test in the same style whenever a new model has an established
reference implementation.

## Conventions and gotchas

- `@beartype` on public constructors and module-level functions; type hints
  everywhere. The exception is `catalog.py`, which imports only the standard
  library so the sizes can be listed without the zoo's dependencies.
  `beartype.typing` and `collections.abc` are both used for
  `Generator`/`Optional` — match the file you're in.
- Linting and formatting are `ruff check` + `ruff format` (config in
  `pyproject.toml`); `codespell` runs over all text with `vollo`
  allow-listed.
- Docstrings state tensor shapes on `forward`. Do this; it is how readers
  navigate the streaming and data-dimension rules.
- Experimental gating is two declarations — `EXPERIMENTAL_MODELS` in `vm.py`,
  and `_experimental=True` on a size — and both are lifted by
  `zoo --experimental`. The refusal with a message is `zoo.check_experimental`,
  so that part is CLI-only. Notes print unconditionally, so an experimental
  result is labelled as one; only the refusal is conditional.
  - Marking a **model** experimental is adding it to the set _and_ the README
    banner; there is still no per-model metadata, so nothing else sees it. Such
    models are benchmarked and tested normally (`moe` is in `benchmarks/`).
  - An experimental **size** is left out of `sweep` unless
    `vm.sweep_experimental` is set, which `zoo --experimental` does, so
    benchmarks never report it. `test_models.py` sets it on every config,
    so the size is still compiled. `nano-llm`'s trained 140M size
    is the current case: it needs four V80s' worth of weight store, so its
    `instance` passes `boards=4` to `vollo_info`, which compiles for that many
    boards' worth of the config's cores, as one program, tracking multi-board
    work. Such a program can't be serialized, hence `allow_unserializable`.
  - See those sizes by hand with `uv run zoo <model> --experimental`.

## Checklist: adding a model

1. `vollo_model_zoo/models/<name>.py` following the contract above: the
   `# /// script` header, no `vollo_model_zoo` imports anywhere, and `mlp.py`'s
   `__main__` block (`rnnt.py`'s for multi-model) copied verbatim.
2. A `SIZES` sweep: monotonic in params or latency, including one
   ~1M-parameter size; expose Vollo trade-offs (fp32 vs bf16, fused vs unfused)
   as paired entries.
3. `uv run zoo <name>` and `uv run zoo <name> --config IA-420f` — check it
   compiles and the metadata column reads well.
4. `uv run pytest -k "test_models and <name>"`.
5. An equivalence test, if a reference implementation exists.
6. `README.md`: category-table row _and_ a prose section explaining the
   architecture and which Vollo feature the file demonstrates.
7. Bump `[project] version` in `pyproject.toml`, committing the `uv.lock` re-lock
   with it — same when you _change_ an existing model.
8. `uv run pre-commit run --all-files`.

## Where to look things up

**What the compiler supports and how fast the hardware is belongs to the SDK
docs, not here.** Go there first and quote nothing back. Two copies:

- **Hosted**, tracking the latest _release_: <https://vollo.myrtle.ai/latest/>.
- **Offline**, matching the compiler you have installed:
  `$SDK/docs/mdbook/src/*.md` in any extracted SDK (in a myrtlepkgs checkout,
  `pkgs/vollo2/release-dir/docs/mdbook/src/`). Prefer this against an unreleased
  build.

The table names pages, not URLs: `api` is
<https://vollo.myrtle.ai/latest/api.html> hosted, `api.md` offline.

| Question                                          | Page                                                      |
| ------------------------------------------------- | --------------------------------------------------------- |
| Is this op supported? Can it run in fp32?         | supported-models — check first when a model won't compile |
| Why did my shape/matmul/reshape fail?             | data-dimension — per-op, incl. "Dynamic weights"          |
| How does `streaming_transform` behave?            | example-2-cnn, example-3-lstm                             |
| `Fp32Activations` / `Fp8Weights` / IO precisions? | example-4-mixed-precision                                 |
| The compile → VM → latency flow `vm.py` wraps?    | example-1-mlp                                             |
| Multi-model programs (`ProgramBuilder`)           | example-5-multi-model                                     |
| What IO latency do I add to a zoo number?         | benchmark-io                                              |
| What does real hardware measure?                  | benchmark-mlp, benchmark-cnn, benchmark-lstm              |
| Compiler/runtime API signatures                   | api                                                       |
| Did behaviour change in this release?             | release-notes, or `$SDK/CHANGELOG.md`                     |

## Pull requests

Open PRs as drafts (`gh pr create --draft`): drafts run no CI, and a PR opened
ready starts the self-hosted CI at once.
