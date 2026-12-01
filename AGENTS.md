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
uv run zoo <model> -j              # machine-readable JSON, failed sizes included
uv run zoo <model> --experimental  # experimental models and sizes need this flag
uv run zoo --help                  # list all models + configs

uv run pytest                      # full suite; slow — dominated by model x config
uv run pytest -k "test_models and mamba2"   # scope it while iterating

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

Either tree holds `python/` (the wheels), `CHANGELOG.md` (first stop when a
latency or compile behaviour changes) and `docs/mdbook/src/*.md` (that build's
docs). Install from it:

```fish
set -x SDK /tmp/vollo-sdk-release/vollo-sdk-<version>

uv pip install --find-links $SDK/python \
  --reinstall-package vollo-compiler --reinstall-package vollo-torch \
  vollo-compiler==<version> vollo-torch==<version>

uv run --no-sync zoo mlp
uv run --no-sync python -c "import importlib.metadata as m; print(m.version('vollo-compiler'))"
```

Two things there are load-bearing:

- **`--no-sync`**: a plain `uv run` re-syncs from `uv.lock` and silently
  reinstalls the pinned version, so results would come from the old compiler with
  no warning. Hence the last line, to confirm what you measured.
- **The `==<version>` pin**: `--find-links` is _additive_ to PyPI, so an
  unpinned re-resolve still prefers the newest PyPI release over the wheels you
  pointed at.

CI needs none of that, because released wheels are on PyPI: the weekly
`update_benchmarks.yml` moves the lock (`uv lock --upgrade-package ...`),
syncs the `benchmarks` group and opens a PR, on which `ci.yml` runs the suite against the new SDK. A red run
there is the regression signal, and merging the lock is what gives `uv run zoo`
users the new compiler.

The weekly workflow never touches the floors in `pyproject.toml`: the minimum
CI leg ignores the lock's direct versions, so a lock-only PR leaves that leg's
result as it was.

### Minimum versions

Every direct dependency in `pyproject.toml`, the Vollo SDK included, has a
`>=` floor, and `ci.yml`'s `minimum` leg runs the suite with all of them at
it. Reproduce it locally:

```fish
set -x UV_RESOLUTION lowest-direct
uv lock && uv sync --all-groups && uv run pytest
```

- **Raise a floor in the PR that needs it** — a model using a compiler feature
  from a newer SDK, say. Raise `vollo-compiler` and `vollo-torch` together.
- Every dependency needs a floor, not just Vollo's.
- Floors are a support claim: the benchmarks only ever measure the locked SDK.
  Changing a floor alone needs no zoo version bump, but commit its `uv.lock`
  re-lock.

## Bump the zoo version when you change what is measured

A latency is a function of the compiler _and_ the zoo code, so a benchmark run
is identified by both, as `<vollo>+zoo.<zoo>` (`vollo_model_zoo/version.py`):

```text
benchmarks/vollo_28.1.0+zoo.0.2.0.json
```

**The zoo version is `[project] version` in `pyproject.toml`, and nothing bumps
it for you.** `update_benchmarks.yml` skips the benchmark run when that filename
exists, so an unbumped version means your change is never measured.

- **Bump** (minor) for any change that moves a number: anything under `models/`
  (architecture, a size in `SIZES`, a constructor default), or `vm.py`, which
  sets the compile options every model is measured with. Commit the `uv.lock`
  re-lock with it.
- **Don't** for README prose, tests or the reporting tooling, nor for the weekly
  SDK lock bump — the SDK version is already the other half of the identity.

Only the latest SDK is re-measured, so a new point lands beside the old ones
rather than replacing them.

## Layout

```text
vollo_model_zoo/
  models/*.py     one file per model — the actual content of the zoo
  vm.py           compile + measure harness
  catalog.py      every model's SIZES as data, without importing torch; builds one size
  zoo.py          `zoo` CLI: run one model, print a table or JSON
  benchmark.py, parse.py, plot.py, report.py, version.py
                  latency-history tooling behind benchmarks/ and plots/
benchmarks/, plots/  generated by the weekly workflow; do not hand-edit
tests/            see "Tests"
.github/workflows ci.yml (lock check + lint + tests, locked and minimum), update_benchmarks.yml (weekly PR)
```

## The model file contract

**We follow the Hugging Face single-file model style** (see `CONTRIBUTING.md`).
Each file must be self-contained, copy-pasteable, and must not import
`vollo_model_zoo` at all. Hard rule — it is what makes the zoo useful to
customers, and `test_catalog.py` checks it. `nano-llm.py` is the one exception,
building on its sibling `mamba2.py`. `mlp.py` is the minimal example,
`gated-deltanet.py` the involved one:

```python
# /// script                     # PEP 723: what `uv run <file>` installs
# requires-python = ">=3.13"
# dependencies = ["beartype", "tabulate", "torch", "vollo-compiler", "vollo-torch"]
# ///

class MyModel(nn.Module):        # public, plain PyTorch, @beartype'd __init__
    ...                          # helper submodules are _private

@beartype
def instance(<hyperparams>, config: vollo_compiler.Config) -> dict:  # builds one size
    input = torch.randn(...)                    # a representative single-batch input
    model = MyModel(...)
    return dict(
        model=model, x=input,
        time_axis=<int | None>,
        meta=dict(...),        # hyperparams shown in the CLI table / benchmark metadata
    )                          # i.e. vm.vollo_info's arguments

SIZES = [dict(...), dict(...)]                 # size sweep; plain data

if __name__ == "__main__":       # standalone only; the zoo never runs this
    ...                          # mlp.py's (rnnt.py's for multi-model), verbatim; tested
```

The zoo finds a model by filename and compiles each of its `SIZES` as built by
`instance` (`vm.get_results`). Hence:

- The **filename is the CLI model name** (`mlp-res-rms.py` → `uv run zoo mlp-res-rms`).
  Hyphenated files are importable only via `importlib.import_module`, which
  tests must use for them.
- `instance` gets the config as a `vollo_compiler.Config`, so a file can read
  e.g. `config.num_cores` without the zoo's `CONFIGS`. Its dict may also set
  `vollo_info`'s other options, such as `allow_dynamic_weights` and
  `quick_compile`.
- The `__main__` block is a copy of the zoo's compile path, not a call into it:
  keep it to the plain compiler API, and in step with `vm.vollo_info`'s options.
- A multi-model file's `instance` returns `dict(entries=[...])` instead, each
  entry a plain dict of `vm.MultiModelEntry`'s fields (`rnnt.py`).

### `SIZES` is data

`catalog.py` reads `SIZES` from the file's source without importing it, so tools
can list every size without torch or the SDK
(`uv run python -m vollo_model_zoo.catalog`) and build one at a time with
`catalog.build(model, name, config)`. So:

- `SIZES` is one top-level assignment of literals, arithmetic and comprehensions
  (`[128] * 3`, `32 * 6 * 4`). It may call `dict`, `list`, `range` and `tuple`,
  but use nothing defined in the file.
- A size's name comes from its arguments in the order they are written
  (`num_layers2-hidden_features512`), so changing an argument, reordering them
  or spelling out a default renames the size for anything that tracks it by
  name.
- `_`-prefixed keys are not arguments but say when the size is swept:
  `_features=["fp8"]` for what the config must provide (`rnnt.py`), and
  `_experimental="why"` for a size swept only on request (`nano-llm.py`).
- A model that isn't yet supported says why in a top-level
  `EXPERIMENTAL = "..."` (`moe.py`), and `zoo` runs it only with
  `--experimental`. It is still benchmarked and tested; an experimental _size_
  is tested but never benchmarked. `catalog.py`'s docstring has the distinction.
- Tools outside the zoo may use only `catalog.listing()` and `catalog.build`;
  keep those stable.

### What `tests/test_models.py` enforces

On every model, on every config:

- At least one size compiles. The one exception: a smaller board on which
  every size hits the activation-function limit `vm._too_small` converts
  (`gsa`'s `expm1`) is skipped.
- A sweep monotonic in `param_count` **or** `latency_spaced` — order `SIZES`
  accordingly. A multi-model file's entries are each checked as a sweep of
  their own.
- At least one size in **0.95M–1.05M parameters**, the "baseline" size models
  are compared at. Show the arithmetic in a comment, as `lstm.py` does.
- No `AllocationError`/`SaveError` on the `V80` or `V80LL` configs. Not fitting
  the smaller boards is tolerated.
- No `ValueError` on _any_ config: `vollo_info` returns it as a value like the
  allocation errors, but unlike "too big" it is never tolerated.

Not enforced, but required: **every model has a multi-layer size**, by
convention the ~1M size stacked two deep (`layers=2`, a plain `nn.Sequential`,
as `mamba1.py`), so the table shows what stacking costs.

## Vollo's execution model

> **The SDK docs are the authority; this is a map, not a copy.** Op support, the
> data-dimension algebra and latencies all change between releases, so this file
> says _which page answers a question_ and keeps only repo-specific detail. Never
> paste a support table or latency figure back in — a stale copy gets trusted.
> If this file contradicts the SDK docs, fix this file.

### Streaming

`time_axis=N` runs `nnir.streaming_transform(N)`, turning a model written over a
whole sequence into a **stateful program consuming one timestep per inference**.
Pass the axis of `input` that is time:

- `1` for `[B, T, F]` (`mlp`, `lstm`)
- `2` for conv models with `[B, C, T]` (`cnn`, `tcn`)
- `0` for `[T, D]` step-style models (`gru`, and every FLA port)
- `None` for a genuinely non-streaming model (`resmlp`)

Two `vollo_torch` building blocks make a model streaming-transformable
([example-2-cnn](https://vollo.myrtle.ai/latest/example-2-cnn.html),
[example-3-lstm](https://vollo.myrtle.ai/latest/example-3-lstm.html) are the
canonical write-ups):

- **`PaddedConv1d`** replaces `torch.nn.Conv1d`, which the streaming transform
  cannot handle. It wants time rightmost — hence the `transpose` sandwiches in
  `mamba1.py`.
- **`Scan`** wraps a `step` module the compiler recognises as a repeated
  application (`gru.py`). Zoo convention: initial state is an
  `nn.Buffer(..., persistent=False)` so `.to()` works without polluting the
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
rule rejects: a model that multiplies two activations, such as reading a matrix
state (the FLA ports) or attention (`swa`), fails without it as "dynamic MatMul
detected". The docs call it advanced, with "non-obvious performance
characteristics" — so reach for it when a matmul won't compile, not to make one
faster.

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
  sequences. Zoo convention: expose it as an `fp32` constructor flag and sweep
  both settings in `SIZES`, so the latency cost is visible in the table.
- `vollo_torch.Fp8Weights()` shrinks weight storage (`rnnt.py`). Only some
  configs provide it, so such a size declares `_features=["fp8"]`.
- Inputs/outputs are bf16 unless `to_nnir` gets `inputs_precisions` /
  `outputs_precisions` — `vollo_fn` in `tests/test_approx.py` is the one place
  here that does.

### Cost model

- Configs are `<cores>×<block size>` (`Config.num_cores`, `.block_size`), and
  work rounds up to whole blocks — hence sweeps using sizes like `32 * 6 * 4`.
- `vollo_torch.CorePartition` pins part of a model to a core. Zoo convention:
  `head_partitions` splits a layer's heads into one group per core
  (`mamba2.py`).
- The VM is a **near cycle-accurate** simulation modelling **no
  host↔accelerator IO**, which dominates end-to-end latency for the smallest
  models; get IO figures from
  [benchmark-io](https://vollo.myrtle.ai/latest/benchmark-io.html). Zoo numbers
  are compute-only estimates for comparing models and shapes, never end-to-end
  guarantees — `zoo.py`, `report.py` and `benchmarks/README.md` repeat that
  caveat in the same wording; keep it consistent.
- `latency_spaced` is an isolated inference, `latency_contiguous` back-to-back.
  An optimisation can move one and not the other, so look at both.
- **Fusing is not always faster**: `ffn-swiglu.py` sweeps `fuse=True/False` to
  show a GPU-style fused projection _slowing down_ a Vollo program. Preserve
  that kind of pedagogical pairing.
- `quick_compile=True` skips optimization passes to cut compile time; drop it
  when chasing the last few percent.

## `vm.py`

The signatures are in the file; what is not obvious from them:

- **Compile failures are values.** `vollo_info` returns `Ok` or a caught
  `AllocationError | SaveError | ValueError`, so a sweep can report "too big"
  per size.
- **A missing config feature is not.** The compiler rejects, say, an fp8 model
  on a config without fp8 with a bare `RuntimeError` that `vollo_info` does
  _not_ catch, so such a size must be left out with `_features`, which `sweep`
  honours.
- **`boards=N`** compiles for N boards' worth of the config's cores as one
  program, a stand-in for multi-board work (`nano-llm.py`'s experimental size).
  Such a program can't be serialized, hence `allow_unserializable`.
- `meta` keys prefixed `_` are hidden from the `zoo` table.

## Debugging a model: observing the NNIR

`vollo_info` returns a latency or an error, which is the wrong granularity when
a model won't compile or is mysteriously slow. **Drop below the harness and
print the NNIR** — the compiler's own view of your model.

Note that **the `zoo` table hides failures**: a size that fails to compile
silently vanishes from it. Use `-j` to see it (`{"ValueError": "<message>"}`),
or go manual. This runs as-is with `uv run python <file>`; swap in your model:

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
  `Fp32Activations()` flips its nodes' `activation_precision` to `F32`. A node
  inside the block that stays `Bf16` has no fp32 support, so read the support
  table rather than arguing with the compiler.
- **Verify the streaming transform.** The time axis should disappear from every
  shape (here `[1, 5, 64]` → `[1, 64]`).
- **See what your PyTorch lowered to.** Ops fuse and rename — `relu` becomes
  `Clamp`. When the data dimension complains about an op you didn't write, this
  is where you find it.

Two caveats:

- The `vN` in `Id(0v2)` is a graph version that changes as the graph is
  transformed, so diff on structure and shapes, never ids.
- `to_nnir` aggregates unsupported ops into one plain **`ValueError`** whose
  message names them (`unsupported function 'fft_fft': found 1`) —
  cross-reference against
  [supported-models](https://vollo.myrtle.ai/latest/supported-models.html).

Two levels further out:

- **The fx graph**, if `to_nnir` fails before producing anything. After
  `prepare_shape`, every node of `model.graph` carries `tensor_meta` plus the
  `vollo_*` keys the precision and partition contexts set, so you can confirm a
  context reached a node before NNIR exists. Use `.get()`: not every node has
  them.

  ```python
  for n in model.graph.nodes:
      print(n.op, n.target, n.meta["tensor_meta"].shape, n.meta.get("vollo_fp32_activations"))
  ```

- **`program.metrics()`** for an `AllocationError`. Its `repr` is useless; read
  the named fields, mostly **per-core lists**: `tensor_ram_used` against
  `tensor_ram_depth` (likewise `weight_store_*`) says which store you blew and
  by how much; all the load on core 0 with the rest at zero says the model isn't
  spread across cores.

## Tests

- `test_models.py` — the bulk test: every model × every config, asserting the
  invariants above. Slow; scope with `-k`.
- `test_catalog.py` — the model file contract: `SIZES` reads the same from
  source as on import, every size builds, a model file imports nothing from the
  zoo, and its `__main__` block is the shared one and runs.
- `test_<model>.py` — numerical equivalence against a reference implementation
  (`torch.nn.GRU`, FLA's layers), loading the reference's state dict. The FLA
  ones are skipped without CUDA. The README points customers at these as the
  canonical "how do I load my trained weights into the zoo model" example —
  keep them working, and add one whenever a new model has an established
  reference implementation.

## Conventions and gotchas

- `@beartype` on public constructors and module-level functions; type hints
  everywhere. The exception is `catalog.py`, which imports only the standard
  library so the sizes can be listed without the zoo's dependencies.
- Docstrings state tensor shapes on `forward`. Do this; it is how readers
  navigate the streaming and data-dimension rules.

## Checklist: adding a model

1. `vollo_model_zoo/models/<name>.py` following the contract above: the
   `# /// script` header, no `vollo_model_zoo` imports anywhere, and `mlp.py`'s
   `__main__` block (`rnnt.py`'s for multi-model) copied verbatim.
2. A `SIZES` sweep: monotonic in params or latency, including one ~1M-parameter
   size and a multi-layer size; expose Vollo trade-offs (fp32 vs bf16, fused vs
   unfused) as paired entries.
3. `uv run zoo <name>` and `uv run zoo <name> --config IA-420f` — check it
   compiles and the metadata column reads well.
4. `uv run pytest -k "test_models and <name>"`.
5. An equivalence test, if a reference implementation exists.
6. `README.md`: a table row _and_ a section, in the table's order, explaining
   the architecture and which Vollo feature the file demonstrates.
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
