import os
import time
from collections import defaultdict
from itertools import pairwise

import pytest
from beartype import beartype
from vollo_compiler import AllocationError, SaveError

from vollo_model_zoo import catalog, vm
from vollo_model_zoo.vm import CONFIGS, DEFAULT_CONFIG, Ok, get_results_by_size

# How long compiling what `uv run zoo <model>` sweeps may take, in seconds.
ZOO_SECONDS = 10


def is_sorted(xs, *, key):
    return all(a <= b for a, b in pairwise(map(key, xs)))


# Every model, including experimental, is tested.
_MODELS = catalog.models()

# On three of the five configs, as the other two compile the same programs:
# V80LL as V80, and NT400D11 as IA-420f, cycle for cycle in the benchmarks,
# which still measure all five every week.
#
# `ZOO_TEST_CONFIGS` picks others, comma-separated: CI's minimum-versions leg
# tests one.
_CONFIGS = (os.environ.get("ZOO_TEST_CONFIGS") or "V80,IA-420f,IA-840f").split(",")
assert set(_CONFIGS) <= set(CONFIGS), _CONFIGS


@pytest.mark.parametrize(
    "config",
    # The default config's sweep is the one held to `ZOO_SECONDS`.
    [
        pytest.param(c, marks=pytest.mark.timed) if c == DEFAULT_CONFIG else c
        for c in _CONFIGS
    ],
)
@pytest.mark.parametrize("model_name", _MODELS)
@beartype
def test_models(model_name: str, config: str, monkeypatch):
    # Experimental sizes too, on every tested config that can run them.
    monkeypatch.setattr(vm, "sweep_experimental", True)
    results: list[Ok] = []
    failures: list[AllocationError | SaveError] = []

    # Timed as it goes, so the limit on `zoo` below costs no extra compile.
    zoo_seconds = 0.0
    sweep = get_results_by_size(model_name, config=config)
    while True:
        start = time.perf_counter()
        size, size_results = next(sweep, (None, []))
        if size is None:
            break
        # `zoo` leaves the experimental sizes out unless asked.
        if "_experimental" not in size:
            zoo_seconds += time.perf_counter() - start

        for r in size_results:
            match r:
                case Ok():
                    results.append(r)
                case AllocationError() | SaveError():
                    if config in ("V80", "V80LL"):
                        raise r
                    failures.append(r)
                case _:
                    raise ValueError(f"Unexpected result type: {type(r)}")

    # Not fitting a smaller board is tolerated (above), but every size failing
    # only when each hit the activation-function limit `vm._too_small`
    # converts (gsa's expm1); it re-raises any other cause. Say so rather than
    # pass silently.
    if failures and not results:
        for failure in failures:
            vm._too_small(RuntimeError(str(failure)))
        pytest.skip(f"{model_name} fits no size on {config}")
    assert len(results) > 0, f"Model {model_name} returned no results"

    # Each entry of a multi-model file (its `prog`) is a sweep of its own.
    sweeps = defaultdict(list)
    for r in results:
        sweeps[(r.meta or {}).get("prog")].append(r)
    for sweep in sweeps.values():
        param_sorted = is_sorted(sweep, key=lambda r: r.param_count)
        speed_sorted = is_sorted(sweep, key=lambda r: r.latency_spaced.microseconds)
        assert param_sorted or speed_sorted

    # There should be at least one result close to 1-mill parameters, aka the "baseline"
    assert any(0.95e6 < r.param_count < 1.05e6 for r in results)

    # `uv run zoo <model>` is the first thing a customer runs, so its sweep
    # compiles in seconds. A model that goes over needs a smaller sweep or
    # `quick_compile`, not a higher limit. Only on the config `zoo` defaults
    # to: this is a limit on what a customer waits for, not on the compiler.
    # Not under `pytest -n`, where the compiles of other tests slow this one.
    if config == DEFAULT_CONFIG and "PYTEST_XDIST_WORKER" not in os.environ:
        assert zoo_seconds < ZOO_SECONDS, (
            f"zoo {model_name} compiles for {zoo_seconds:.1f}s"
        )
