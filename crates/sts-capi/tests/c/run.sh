#!/usr/bin/env bash
# Builds tests/c/block_test.c against the static library and runs it (args are passed on: a
# replay file times act+fill). Usage, from the repository root:
#   cargo build --profile opt -p sts-capi && crates/sts-capi/tests/c/run.sh [runs.txt]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
lib="${STS_CAPI_LIB:-$root/target/opt/libsts_capi.a}"
out="${TMPDIR:-/tmp}/sts_capi_block_test"
cc -std=c11 -O2 -Wall -Wextra -Werror -I"$here/../../include" "$here/block_test.c" "$lib" \
  -lpthread -ldl -lm -o "$out"
"$out" "$@"
