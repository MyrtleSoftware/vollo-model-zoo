# AGENTS.md

Read [@CONTRIBUTING.md](./CONTRIBUTING.md) first: it has the rules for a model
file, its sizes, the tests, the SDK version and when to bump the zoo's version.
This file adds what you need in order to work in the code and is not obvious
from reading it.

The zoo is PyTorch models compiled with the Vollo SDK and measured on its VM:
no FPGA, no `vollo-rt`.

## Commands

```fish
uv run zoo <model>                 # latency table on a V80
uv run zoo <model> --config IA-420f
uv run zoo <model> -j              # JSON, failed sizes included
uv run zoo <model> --markdown      # to paste into an issue or PR
uv run zoo <model> --experimental  # experimental models and sizes
uv run zoo --help                  # every model and config

uv run pytest -k "test_models and <model>"
uv run pre-commit run --all-files
```

- The `zoo` table leaves out a size that fails to compile. Use `-j` to see it.
- CI runs `pytest -x`, so a red run shows only the first failure.
- CI's `minimum` leg runs with every direct dependency at its floor. To
  reproduce it (this rewrites `uv.lock`; `git restore uv.lock` afterwards):

  ```fish
  set -x UV_RESOLUTION lowest-direct
  uv lock && uv sync --all-groups && uv run pytest
  ```

## Layout

```text
vollo_model_zoo/
  models/*.py    one file per model
  vm.py          the compile-and-measure harness, and the configs
  catalog.py     reads each model's SIZES from source; builds one size
  zoo.py         the `zoo` command
  fpga.py        `python -m vollo_model_zoo.fpga {compile,collect,config}`: the
                 hardware path of scripts/fpga-benchmark.sh
benchmark/
  *.py           what the weekly workflow generates data/ with; not installed,
                 run as `python -m benchmark.<module>`
  README.md      the generated report; do not edit by hand
  site/          the benchmark website's page, which plots data/ in the browser
  data/          the generated results; do not edit by hand
scripts/
  fpga-benchmark.sh  runs the zoo on a Vollo card
tests/
  models/
    test_models.py   every model on every config
    test_<model>.py  a model against its reference implementation
  benchmark/         the benchmark tooling
  test_catalog.py    the model file contract
  test_fpga.py       `fpga.py`'s `compile`, `collect` and the card's config
                     detection, without a card
```

## The harness

- `vm.get_results` imports the model file, and for each size passes what
  `instance` returns to `vm.vollo_info` (or `vm.vollo_multi_model_info`, for
  `dict(entries=[...])`). So `instance`'s dict can also set `vollo_info`'s
  options: `allow_dynamic_weights`, `quick_compile`.
- `vollo_info` returns an `AllocationError`, `SaveError` or `ValueError` rather
  than raising it, so a sweep can report a size as too big. `test_models.py`
  tolerates the first two on the smaller boards, and a `ValueError` (an
  unsupported op) nowhere.
- Any other compiler error is a `RuntimeError`, which `vollo_info` lets through
  and which ends the sweep. A data-dimension failure is one. So is a size that
  needs a feature the config lacks, which is why such a size declares
  `_features`.
- A model file's `__main__` block is a copy of this compile path, not a call
  into it. If you change how `vollo_info` compiles, change `mlp.py`'s and
  `rnnt.py`'s blocks and every copy of them; `test_catalog.py` requires the
  copies to match.
- A size's `meta` is its label in the benchmark website's plots, so changing it
  starts a new series. An argument added to an existing model goes into `meta`
  only when it is set (`mamba1.py`'s `fp32`).
- `meta` holds only what differs between `SIZES`, under short keys (`hidden`,
  `heads`, `dh`, `ek`), so the legend stays readable. A hyperparameter every size
  shares doesn't tell the lines apart, and neither does a value derived from the
  config (a head-partition count), since a plot covers one config.
- Tools outside the repo use `catalog.listing()` and `catalog.build()`; keep
  their signatures. `build`'s `config` is a zoo config's name or a
  `vollo_compiler.Config`; `fpga.py` passes the card's hw config, so a size is
  shaped for the cores it is compiled for.
- `vm.runs_on` and `vm.in_sweep` (whether a size is swept: `runs_on` allows it
  and it isn't `_experimental` unless `sweep_experimental` is set) take a zoo
  config's name or a `vc.Config`; `fpga.py` checks them against a card's hw
  config.
- Tests import a hyphenated model file with `importlib.import_module`.

## Running against a different Vollo SDK

Get a directory of wheels, from a released `.run` bundle
([releases](https://github.com/MyrtleSoftware/vollo-sdk/releases)):

```fish
./vollo-sdk-<version>.run --target <dir> --noexec --accept
```

or, for an unreleased SDK, from a myrtlepkgs checkout:

```fish
nix-build ~/myrtlepkgs -A vollo2.release.vollo-sdk-release --out-link ~/vollo-sdk-release
```

Either holds `python/` (the wheels), `CHANGELOG.md` and `docs/mdbook/src/`
(that build's docs). Install from it and run without syncing:

```fish
set -x SDK ~/vollo-sdk-release/vollo-sdk-<version>

uv pip install --find-links $SDK/python \
  --reinstall-package vollo-compiler --reinstall-package vollo-torch \
  vollo-compiler==<version> vollo-torch==<version>

uv run --no-sync zoo mlp
uv run --no-sync python -c "import importlib.metadata as m; print(m.version('vollo-compiler'))"
```

- Without `--no-sync`, `uv run` reinstalls the locked SDK and says nothing.
  The last line confirms which compiler you measured.
- Without the `==<version>` pin, uv prefers the newest release on PyPI to the
  wheels in `--find-links`.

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
- `vollo_model_zoo/fpga.py` saves programs, which the VM path never does:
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
- The results JSON has the shape of `benchmark/data/*.json`, though its latencies are
  measured on the card, so unlike the VM's they include host↔accelerator IO.
  Hence its config is the zoo's suffixed with `-FPGA` (`V80-FPGA`,
  `benchmark/parse.py`'s `FPGA_SUFFIX`), which `report` and the website keep
  apart from the VM's. The VM's results are stored under the plain name (`V80`)
  and labelled `-VM` (`VM_SUFFIX`) only when `parse` reads them, so the history
  in past benchmark files stays one series.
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

## Writing a model for Vollo

The existing models are the examples to copy; the table says which.

| To see                                             | Read                              |
| -------------------------------------------------- | --------------------------------- |
| The minimal file                                   | `mlp.py`                          |
| Convolutions over time (`PaddedConv1d`)            | `cnn.py`, `tcn.py`                |
| A recurrence (`vollo_torch.nn.Scan`)               | `gru.py`                          |
| A port of an FLA layer, with its test              | `gated-deltanet.py`               |
| Several models in one program                      | `rnnt.py`                         |
| fp8 weights, and a size gated on `_features`       | `rnnt.py`                         |
| A model that doesn't stream                        | `resmlp.py`                       |
| A pairing that shows a cost (`fuse`)               | `ffn-swiglu.py`                   |

- **Streaming.** `time_axis=N` makes the compiled program consume one step
  along axis `N` of the input per inference. The zoo's inputs are
  `[batch, time, features]` (`1`), `[batch, channels, time]` for convolutions
  (`2`) or `[time, features]` (`0`).
- **The data dimension.** Every activation has exactly one, and most compile
  errors about shapes come from it. The models that juggle shapes mark it with
  `!` in a shape comment on each intermediate, `[h 2 dk!]`; do the same.
- **`allow_dynamic_weights=True`** is needed where two activations are
  multiplied together, as when a port reads its matrix state or `swa.py`
  attends. Without it the compile fails with "dynamic MatMul detected". Set it
  for that reason, not for speed.
- **Precision.** Compute is bf16 by default. A model with long-lived state
  takes an `fp32` constructor argument that wraps the state update in
  `vollo_torch.Fp32Activations()`, and its `SIZES` sweep both settings. Check
  in the NNIR (below) that the context reached the ops you meant.
- **Cores.** A config is a number of cores and a block size
  (`config.num_cores`, `config.block_size`). Latency moves in steps as a width
  crosses a block boundary, hence sizes like `32 * 6 * 4`. `head_partitions`
  pins groups of a layer's heads to cores with `vollo_torch.CorePartition`
  (`mamba2.py`).
- **Latency.** The VM models compute only, not IO to and from the host.
  `zoo.py`, `benchmark/report.py`, `benchmark/README.md` and
  `benchmark/site/index.html` print the same sentence saying so; keep them
  the same. `latency_spaced` is one inference alone, `latency_contiguous` back
  to back, and a change can move only one of them.
- **`quick_compile=True`** trades optimization for compile time. Remove it
  when comparing small differences.
- **The FLA ports** share helpers (`_exp`, `_short_conv`, `_ShortConvolution`,
  `_gated_rmsnorm`, ...) by copy, since a model file imports nothing. Make a
  fix to one in every file that has it. The README's "FLA ports" section has
  their other conventions.

## Debugging a model: observing the NNIR

When a model won't compile or is slow, print the NNIR, which is the compiler's
view of the model. Run this with `uv run python <file>`:

```python
import torch, vollo_compiler as vc, vollo_torch as vt
from vollo_model_zoo.models.mlp import MLP

model = MLP(num_layers=2, in_features=64, out_features=64, hidden_features=64)
x = torch.randn(1, 5, 64)

model, _ = vt.fx.prepare_shape(model, x)   # torch.fx trace, with shapes
nnir = vt.fx.nnir.to_nnir(model)           # unsupported ops raise ValueError here
print(nnir)
streamed, _ = nnir.streaming_transform(1)  # the time_axis that `instance` returns
print(streamed)
program = streamed.to_program(vc.Config.amd_v80_c6b32())
program.pack()                             # AllocationError is raised here
```

Each line is a node: its id, the fx name it came from in parentheses, the op
with its precisions, and the output shape.

```text
Id(1v2) - (linear) Linear(weight: (64, 64), weight_precision: Bf16, bias: 64, input: Id(0)) - [1, 5, 64]
Id(2v2) - (relu) Clamp(min: 0, max: None, input: Id(1), activation_precision: Bf16) - [1, 5, 64]
```

- **Precision.** A node inside `Fp32Activations()` has
  `activation_precision: F32`. One that stays `Bf16` has no fp32 support.
- **Streaming.** After the transform the time axis is gone from every shape:
  `[1, 5, 64]` becomes `[1, 64]`.
- **Lowering.** Ops are renamed and fused (`relu` is a `Clamp`), so this is
  where to find an op the compiler names that you didn't write.
- The `vN` in an id changes with every transform. Compare structure and
  shapes, not ids.

If `to_nnir` itself fails, look at the fx graph after `prepare_shape`. Each
node's `meta` has its shape and the `vollo_*` keys the precision and partition
contexts set; the output node has none of those keys, so use `.get()`:

```python
for n in model.graph.nodes:
    print(n.op, n.target, n.meta["tensor_meta"].shape, n.meta.get("vollo_fp32_activations"))
```

For an `AllocationError`, read the fields of `program.metrics()`, which are
mostly one entry per core: `tensor_ram_used` against `tensor_ram_depth`, and
`weight_store_used` against `weight_store_depth`. Its `repr` prints nothing
useful.

## Where to look things up

The SDK docs are at <https://vollo.myrtle.ai/latest/> for the latest release,
and in `docs/mdbook/src/*.md` of an extracted SDK for the build you have. Each
page below is `<page>.html` in the first and `<page>.md` in the second.

| Question                                          | Page                                         |
| ------------------------------------------------- | -------------------------------------------- |
| Is this op supported? Can it run in fp32?         | supported-models                             |
| Why did my shape, matmul or reshape fail?         | data-dimension                               |
| How does `streaming_transform` behave?            | example-2-cnn, example-3-lstm                |
| `Fp32Activations`, `Fp8Weights`, IO precisions?   | example-4-mixed-precision                    |
| The compile and measure flow that `vm.py` wraps?  | example-1-mlp                                |
| Multi-model programs (`ProgramBuilder`)?          | example-5-multi-model                        |
| What IO latency do I add to a zoo number?         | benchmark-io                                 |
| What does real hardware measure?                  | benchmark-mlp, benchmark-cnn, benchmark-lstm |
| Compiler API signatures?                          | api                                          |
| Did behaviour change in this release?             | release-notes, or the SDK's `CHANGELOG.md`   |
