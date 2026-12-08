#!/usr/bin/env bash
# Builds tests/c/block_test.c and tests/c/env_test.c against the static library and runs them
# (args are passed on to block_test: a replay file times act+fill). Usage, from the repository root:
#   cargo build --profile opt -p sts-capi && crates/sts-capi/tests/c/run.sh [runs.txt]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
lib="${STS_CAPI_LIB:-$root/target/opt/libsts_capi.a}"
dir="${TMPDIR:-/tmp}"
for t in block_test env_test; do
  cc -std=c11 -O2 -Wall -Wextra -Werror -I"$here/../../include" "$here/$t.c" "$lib" \
    -lpthread -ldl -lm -o "$dir/sts_capi_$t"
done
"$dir/sts_capi_env_test"
"$dir/sts_capi_block_test" "$@"
