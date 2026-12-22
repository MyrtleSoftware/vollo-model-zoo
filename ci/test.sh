#!/usr/bin/env bash
#
# Run a leg of CI: ci/test.sh locked|minimum
#
# locked:  uv.lock, i.e. what `uv run zoo` users get, and what the weekly
#          update_vollo.yml moves to each new Vollo release. Lints too.
# minimum: every direct dependency at pyproject.toml's floor. This rewrites
#          uv.lock, so `git restore uv.lock` afterwards.

set -euo pipefail

cd "$(dirname "$0")/.."

case ${1:-} in
locked)
	echo "Failing on purpose, to test the check" >&2
	false
	;;
minimum)
	# Exported, so each `uv run` agrees with this lock rather than re-resolving
	# back to uv.lock's. Direct dependencies go to their floors; transitive ones
	# keep uv.lock's versions where they can, so this leg moves only when a floor
	# does.
	export UV_RESOLUTION=lowest-direct
	export ZOO_TEST_CONFIGS=V80
	uv lock
	;;
*)
	echo "usage: ci/test.sh locked|minimum" >&2
	exit 2
	;;
esac

uv sync --all-groups
uv pip list

if [ "$1" = locked ]; then
	uv run --group dev pre-commit run --all-files
fi

# Compile the tests' C++ extensions afresh
TORCH_EXTENSIONS_DIR=$(mktemp -d)
export TORCH_EXTENSIONS_DIR
trap 'rm -rf "$TORCH_EXTENSIONS_DIR"' EXIT

# The timed tests by themselves, as their limit is on a compile that nothing
# else disturbs. Then the rest, four at a time: one compile already uses several
# cores, and a fifth at once gains nothing.
uv run --group test pytest -x -m timed
uv run --group test pytest -x -n 4 -m "not timed"
