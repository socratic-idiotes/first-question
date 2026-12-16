#!/usr/bin/env bash
# _launch_harness.sh — Ephemeral harness launcher (pi, opencode) for local llama-server scripts.
# Sourced by ~/bonsai/scripts/qwen4 and ~/bonsai/scripts/bonsai.
#
# Expected variables from caller:
#   HARNESS        : "pi" | "opencode"
#   MODEL_ALIAS    : e.g. "qwen4" | "bonsai"
#   MODEL_DISPLAY  : e.g. "Qwen4-35B-A3B (local)"
#   CTX            : context window integer (e.g. 32768)
#   VISION         : 0 | 1
#   NO_THINK       : 0 | 1
#   PORT           : desired port (e.g. 8080)
#   PORT_EXPLICIT  : 0 | 1 (1 if user passed --port)
#   DRY_RUN        : 0 | 1
#   SERVER_ENV     : array of env assignments (e.g. ("GGML_CUDA_FWHT_MMQ=0"))
#   CMD            : array with full llama-server command (uses --port "$PORT")
#   HARNESS_ARGS   : array of extra args forwarded to pi / opencode

launch_with_harness() {
  local harness="$HARNESS"
  local alias_id="$MODEL_ALIAS"
  local display_name="$MODEL_DISPLAY"
  local ctx="$CTX"
  local max_out=8192
  if (( ctx <= 8192 )); then max_out=4096; fi
  local reasoning_bool="true"
  if [[ "${NO_THINK:-0}" -eq 1 ]]; then reasoning_bool="false"; fi
  local vision_bool="false"
  if [[ "${VISION:-0}" -eq 1 ]]; then vision_bool="true"; fi

  # Resolve harness binary
  local harness_bin=""
  case "$harness" in
    pi)
      harness_bin="$(command -v pi 2>/dev/null || echo "$HOME/.local/bin/pi")"
      ;;
    opencode)
      harness_bin="$(command -v opencode 2>/dev/null || echo "$HOME/.opencode/bin/opencode")"
      ;;
    *)
      echo "Error: Unknown harness '$harness'. Supported: pi, opencode" >&2
      exit 1
      ;;
  esac
  if [[ ! -x "$harness_bin" ]]; then
    echo "Error: '$harness' binary not found at $harness_bin" >&2
    exit 1
  fi

  # Check if a matching server is already running on $PORT; otherwise pick a free port (unless --port was explicit)
  local reuse_server=0
  local check_port="$PORT"

  _server_matches_alias() {
    local p="$1"
    curl -sf --max-time 1 "http://127.0.0.1:${p}/health" 2>/dev/null | grep -q '"ok"' || return 1
    curl -sf --max-time 1 "http://127.0.0.1:${p}/v1/models" 2>/dev/null | grep -q "\"${alias_id}\"" || return 1
    return 0
  }

  _port_in_use() {
    local p="$1"
    python3 -c "import socket,sys; s=socket.socket(); r=s.connect_ex(('127.0.0.1',int(sys.argv[1]))); s.close(); sys.exit(0 if r==0 else 1)" "$p"
  }

  if _server_matches_alias "$check_port"; then
    reuse_server=1
  elif _port_in_use "$check_port"; then
    if [[ "${PORT_EXPLICIT:-0}" -eq 1 ]]; then
      echo "Error: Port $check_port is already in use by another process (not '$alias_id')." >&2
      exit 1
    fi
    # Find next free port starting at 18080
    for cand in $(seq 18080 18120); do
      if _server_matches_alias "$cand"; then
        check_port="$cand"
        reuse_server=1
        break
      elif ! _port_in_use "$cand"; then
        check_port="$cand"
        break
      fi
    done
  fi

  # Patch --port inside CMD if port changed
  if [[ "$check_port" != "$PORT" ]]; then
    PORT="$check_port"
    for i in "${!CMD[@]}"; do
      if [[ "${CMD[$i]}" == "--port" && $((i + 1)) -lt ${#CMD[@]} ]]; then
        CMD[$((i + 1))]="$PORT"
      fi
    done
  fi

  local base_url="http://127.0.0.1:${PORT}/v1"

  # Build ephemeral harness config payloads
  local oc_json=""
  if [[ "$harness" == "opencode" ]]; then
    oc_json="$(python3 - "$alias_id" "$display_name" "$base_url" "$ctx" "$max_out" "$vision_bool" "$reasoning_bool" <<'PYEOF'
import json, sys
alias_id, name, base_url, ctx, max_out, vis, reas = sys.argv[1:]
cfg = {
    "provider": {
        "local": {
            "name": "Local llama.cpp",
            "npm": "@ai-sdk/openai-compatible",
            "options": {
                "baseURL": base_url,
                "apiKey": "local",
            },
            "models": {
                alias_id: {
                    "name": name,
                    "attachment": vis == "true",
                    "reasoning": reas == "true",
                    "temperature": True,
                    "tool_call": True,
                    "limit": {
                        "context": int(ctx),
                        "output": int(max_out),
                    },
                }
            },
        }
    },
    "model": f"local/{alias_id}",
    "small_model": f"local/{alias_id}",
}
print(json.dumps(cfg))
PYEOF
)"
  fi

  if [[ "${DRY_RUN:-0}" -eq 1 ]]; then
    if [[ "$reuse_server" -eq 1 ]]; then
      echo "# Server: REUSE running $alias_id at $base_url"
    elif [[ "${RELEASE_GATE_ACTIVE:-0}" -eq 1 && -f "${RELEASE_PROXY:-}" ]]; then
      local dry_backend=$((PORT + 100))
      printf '# Backend: env -u LD_LIBRARY_PATH'
      for kv in "${SERVER_ENV[@]:-}"; do [[ -n "$kv" ]] && printf ' %s' "$kv"; done
      printf ' %q' "${CMD[@]}" | sed "s/--port $PORT/--port $dry_backend/; s/--host [^ ]*/--host 127.0.0.1/"
      printf '\n# Proxy  : /usr/bin/python3 %q --upstream http://127.0.0.1:%s --host 127.0.0.1 --port %s\n' "$RELEASE_PROXY" "$dry_backend" "$PORT"
    else
      printf '# Server: env -u LD_LIBRARY_PATH'
      for kv in "${SERVER_ENV[@]:-}"; do [[ -n "$kv" ]] && printf ' %s' "$kv"; done
      printf ' %q' "${CMD[@]}"
      printf '\n'
    fi
    if [[ "$harness" == "pi" ]]; then
      printf '# Harness: %q --agent-dir <ephemeral-dir-with-models.json> --provider local --model %q' "$harness_bin" "$alias_id"
      for a in "${HARNESS_ARGS[@]:-}"; do [[ -n "$a" ]] && printf ' %q' "$a"; done
      printf '\n'
    else
      printf '# Harness: OPENCODE_CONFIG_CONTENT=%q %q --standalone' "$oc_json" "$harness_bin"
      for a in "${HARNESS_ARGS[@]:-}"; do [[ -n "$a" ]] && printf ' %q' "$a"; done
      printf '\n'
    fi
    exit 0
  fi

  _LH_SERVER_PID=""
  _LH_PROXY_PID=""
  _LH_ALIAS_ID="$alias_id"
  _LH_TMP_AGENT_DIR=""
  local server_log="/tmp/${alias_id}-launch-${PORT}.log"
  local proxy_log="/tmp/${alias_id}-release-proxy-${PORT}.log"

  _lh_cleanup() {
    if [[ -n "${_LH_PROXY_PID:-}" ]] && kill -0 "$_LH_PROXY_PID" 2>/dev/null; then
      kill "$_LH_PROXY_PID" 2>/dev/null || true
      wait "$_LH_PROXY_PID" 2>/dev/null || true
      _LH_PROXY_PID=""
    fi
    if [[ -n "${_LH_SERVER_PID:-}" ]] && kill -0 "$_LH_SERVER_PID" 2>/dev/null; then
      echo ""
      echo "Stopping local ${_LH_ALIAS_ID:-model} server (PID $_LH_SERVER_PID)..."
      kill "$_LH_SERVER_PID" 2>/dev/null || true
      wait "$_LH_SERVER_PID" 2>/dev/null || true
      _LH_SERVER_PID=""
    fi
    if [[ -n "${_LH_TMP_AGENT_DIR:-}" && -d "$_LH_TMP_AGENT_DIR" ]]; then
      rm -rf "$_LH_TMP_AGENT_DIR"
      _LH_TMP_AGENT_DIR=""
    fi
  }
  trap _lh_cleanup EXIT INT TERM

  # Start server if not reusing
  if [[ "$reuse_server" -eq 1 ]]; then
    echo "================================================================"
    echo "  $display_name  ->  $harness"
    echo "  Server : Reusing running '$alias_id' at $base_url"
    echo "================================================================"
  else
    local backend_port="$PORT"
    if [[ "${RELEASE_GATE_ACTIVE:-0}" -eq 1 && -f "${RELEASE_PROXY:-}" ]]; then
      backend_port=$((PORT + 100))
      for i in "${!CMD[@]}"; do
        if [[ "${CMD[$i]}" == "--port" && $((i + 1)) -lt ${#CMD[@]} ]]; then
          CMD[$((i + 1))]="$backend_port"
        elif [[ "${CMD[$i]}" == "--host" && $((i + 1)) -lt ${#CMD[@]} ]]; then
          CMD[$((i + 1))]="127.0.0.1"
        fi
      done
    fi
    echo "================================================================"
    echo "  $display_name  ->  $harness"
    echo "  Preset : $DESC"
    if [[ "${RELEASE_GATE_ACTIVE:-0}" -eq 1 && -f "${RELEASE_PROXY:-}" ]]; then
      echo "  Server : Starting at $base_url via readiness-release proxy (backend :${backend_port})"
    else
      echo "  Server : Starting at $base_url (log: $server_log)"
    fi
    echo "================================================================"
    env -u LD_LIBRARY_PATH ${SERVER_ENV[@]+"${SERVER_ENV[@]}"} "${CMD[@]}" > "$server_log" 2>&1 &
    _LH_SERVER_PID=$!

    local ready=0
    for _ in $(seq 1 120); do
      if ! kill -0 "$_LH_SERVER_PID" 2>/dev/null; then
        echo "Error: $alias_id server exited before becoming ready. Last log lines:" >&2
        tail -n 25 "$server_log" >&2
        exit 1
      fi
      if curl -sf --max-time 1 "http://127.0.0.1:${backend_port}/health" 2>/dev/null | grep -q '"ok"'; then
        ready=1
        break
      fi
      sleep 0.5
    done
    if [[ "$ready" -ne 1 ]]; then
      echo "Error: Timed out waiting for $alias_id server on port $backend_port." >&2
      tail -n 25 "$server_log" >&2
      exit 1
    fi
    if [[ "${RELEASE_GATE_ACTIVE:-0}" -eq 1 && -f "${RELEASE_PROXY:-}" ]]; then
      /usr/bin/python3 "$RELEASE_PROXY" --upstream "http://127.0.0.1:${backend_port}" --host "127.0.0.1" --port "$PORT" > "$proxy_log" 2>&1 &
      _LH_PROXY_PID=$!
      local proxy_ready=0
      for _ in $(seq 1 20); do
        if ! kill -0 "$_LH_PROXY_PID" 2>/dev/null; then
          echo "Error: release proxy exited before becoming ready. Last log lines:" >&2
          tail -n 20 "$proxy_log" >&2
          exit 1
        fi
        if curl -sf --max-time 1 "http://127.0.0.1:${PORT}/health" 2>/dev/null | grep -q '"ok"'; then
          proxy_ready=1
          break
        fi
        sleep 0.2
      done
      if [[ "$proxy_ready" -ne 1 ]]; then
        echo "Error: Timed out waiting for release proxy on port $PORT." >&2
        tail -n 20 "$proxy_log" >&2
        exit 1
      fi
    fi
    echo "Server ready — launching $harness (global config files untouched)..."
  fi

  # Launch chosen harness cleanly
  local rc=0
  if [[ "$harness" == "pi" ]]; then
    _LH_TMP_AGENT_DIR="$(mktemp -d "/tmp/pi-${alias_id}-XXXXXX")"
    local src_agent_dir="$HOME/.pi/agent"
    if [[ -d "$src_agent_dir" ]]; then
      for item in "$src_agent_dir"/* "$src_agent_dir"/.[!.]*; do
        [[ -e "$item" ]] || continue
        local base
        base="$(basename "$item")"
        [[ "$base" == "models.json" ]] && continue
        ln -s "$item" "$_LH_TMP_AGENT_DIR/$base"
      done
    fi
    python3 - "$src_agent_dir/models.json" "$_LH_TMP_AGENT_DIR/models.json" "$alias_id" "$display_name" "$base_url" "$ctx" "$max_out" "$vision_bool" "$reasoning_bool" <<'PYEOF'
import json, os, sys
src_path, dst_path, alias_id, name, base_url, ctx, max_out, vis, reas = sys.argv[1:]
data = {"$schema": "https://pi.dev/schemas/models.schema.json", "providers": {}}
if os.path.exists(src_path):
    try:
        with open(src_path) as f:
            existing = json.load(f)
        if isinstance(existing, dict):
            data = existing
            data.setdefault("providers", {})
    except Exception:
        pass

inputs = ["text", "image"] if vis == "true" else ["text"]
data["providers"]["local"] = {
    "name": "Local llama.cpp",
    "baseUrl": base_url,
    "api": "openai-completions",
    "apiKey": "local",
    "authHeader": False,
    "models": [
        {
            "id": alias_id,
            "name": name,
            "reasoning": reas == "true",
            "input": inputs,
            "contextWindow": int(ctx),
            "maxTokens": int(max_out),
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": False,
                "supportsUsageInStreaming": True,
                "maxTokensField": "max_tokens",
            },
        }
    ],
}
with open(dst_path, "w") as f:
    json.dump(data, f, indent=2)
PYEOF
    set +e
    "$harness_bin" --agent-dir "$_LH_TMP_AGENT_DIR" --provider local --model "$alias_id" ${HARNESS_ARGS[@]+"${HARNESS_ARGS[@]}"}
    rc=$?
    set -e
  else
    set +e
    OPENCODE_CONFIG_CONTENT="$oc_json" "$harness_bin" --standalone ${HARNESS_ARGS[@]+"${HARNESS_ARGS[@]}"}
    rc=$?
    set -e
  fi

  _lh_cleanup
  return "$rc"
}
