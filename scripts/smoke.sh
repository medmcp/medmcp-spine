#!/usr/bin/env bash
# Offline stdio smoke test for a built medmcp-spine image.
#
# Drives initialize -> tools/list -> the two catalogue tools over stdin, with
# --network none, and asserts that every line on stdout parses as JSON, that
# exactly the three tools are registered, and that the baked weights are found.
# A CPU-only check: it never runs inference, so it needs no GPU and takes seconds.
#
# Usage: scripts/smoke.sh [image-tag]
set -euo pipefail

TAG="${1:-medmcp-spine:dev}"
OUT="$(mktemp -d)"
trap 'rm -r "$OUT"' EXIT

{
    printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"smoke","version":"0"}}}'
    printf '%s\n' '{"jsonrpc":"2.0","method":"notifications/initialized"}'
    printf '%s\n' '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
    printf '%s\n' '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"list_spine_models","arguments":{}}}'
    printf '%s\n' '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"list_spine_labels","arguments":{"modality":"ct"}}}'
    # Hold stdin open: closing it tears the stdio transport down before the
    # responses are written, and they are simply lost.
    sleep 25
} | timeout 180 docker run --rm -i --network none "$TAG" \
    > "$OUT/stdout.jsonl" 2> "$OUT/stderr.log" || true

python3 - "$OUT/stdout.jsonl" "$OUT/stderr.log" <<'PY'
import json
import sys

stdout_path, stderr_path = sys.argv[1], sys.argv[2]
messages = []
for number, line in enumerate(open(stdout_path), start=1):
    if not line.strip():
        continue
    try:
        messages.append(json.loads(line))
    except json.JSONDecodeError:
        print(f"stderr tail:\n{open(stderr_path).read()[-2000:]}", file=sys.stderr)
        raise SystemExit(
            f"line {number} on the protocol stream is not JSON: {line[:200]!r}. Something in "
            "the server process printed to stdout."
        ) from None

by_id = {message.get("id"): message for message in messages if "id" in message}
missing = {1, 2, 3, 4} - set(by_id)
if missing:
    print(f"stderr tail:\n{open(stderr_path).read()[-2000:]}", file=sys.stderr)
    raise SystemExit(f"no response for request id(s) {sorted(missing)}")

names = {tool["name"] for tool in by_id[2]["result"]["tools"]}
expected = {"segment_spine", "list_spine_models", "list_spine_labels"}
assert names == expected, f"registered {sorted(names)}, expected {sorted(expected)}"

models = json.loads(by_id[3]["result"]["content"][0]["text"])
assert models["weights_present"], f"weights not found in the image: {models}"
assert not models["warnings"], models["warnings"]
baked = {model["model_id"] for model in models["available"]}
for model_id in ("t2w", "ct", "instance", "ct_instance", "t2w_labeling", "ct_labeling"):
    assert model_id in baked, f"{model_id} is not baked: {sorted(baked)}"

labels = json.loads(by_id[4]["result"]["content"][0]["text"])
assert set(labels["semantic"]) == {"ct"}, labels["semantic"].keys()

print(f"offline smoke OK: {len(messages)} messages, tools {sorted(names)}, baked {sorted(baked)}")
PY
