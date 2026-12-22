#!/usr/bin/env bash
#
# Run a leg of ci/test.sh on a Jenkins machine: ci/jenkins.sh <leg>
#
# The machine needs git, curl, ninja, a C++ compiler and an NVIDIA driver. uv,
# Python and every cache live in a directory of CI's own, which no other job on
# the machine can break.

set -euo pipefail

uv_version=0.14.0
uv_sha256=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9

home=$HOME/.cache/vollo-model-zoo-ci
uv_dir=$home/uv-$uv_version
if [ ! -x "$uv_dir/uv" ]; then
	mkdir -p "$home"
	tmp=$(mktemp -d "$home/uv.XXXXXX")
	curl -fsSL --retry 3 -o "$tmp/uv.tar.gz" \
		"https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz"
	echo "$uv_sha256  $tmp/uv.tar.gz" | sha256sum --check --quiet
	tar -xzf "$tmp/uv.tar.gz" -C "$tmp" --strip-components=1
	mkdir -p "$uv_dir"
	mv "$tmp/uv" "$uv_dir/uv"
	rm -r "$tmp"
fi

export PATH=$uv_dir:$PATH
export UV_CACHE_DIR=$home/uv-cache
export UV_PYTHON_INSTALL_DIR=$home/python
export UV_PYTHON_PREFERENCE=only-managed
export PRE_COMMIT_HOME=$home/pre-commit

exec ci/test.sh "$1"
