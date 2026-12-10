#!/usr/bin/env bash
set -u
unset LD_LIBRARY_PATH
MODEL="$HOME/bonsai/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
HARNESS="$HOME/bonsai/scripts/bench_server.py"

PRE_LIB="/home/anon/bio-dome/lib/python3.14/site-packages/nvidia/cu13/lib:$HOME/bonsai/bin/prebuilt"
PRE_BENCH="$HOME/bonsai/bin/prebuilt/llama-bench"
PRE_SRV="$HOME/bonsai/bin/prebuilt/llama-server"
CUS_BENCH="$HOME/bonsai/bin/custom/llama-bench"
CUS_SRV="$HOME/bonsai/bin/custom/llama-server"

OT='(token_embd\.weight|blk\.64\..*)=CPU'

echo "=== 1. APPLES-TO-APPLES CPU CHECK (ngl=0, default b/ub) ==="
LD_LIBRARY_PATH="$PRE_LIB" "$PRE_BENCH" -m "$MODEL" -p 512 -n 64 -r 2 -t 6 -fa 1 -lm none -ngl 0 -o md
"$CUS_BENCH" -m "$MODEL" -p 512 -n 64 -r 2 -t 6 -fa 1 -lm none -ngl 0 -o md

echo ""
echo "=== 2. 100% GPU ATTEMPT (-ngl 99, ZERO transformer layers on CPU!) ==="
for ctx in 4096 8192; do
  for ub in 128 64; do
    LD_LIBRARY_PATH="$PRE_LIB" python3 "$HARNESS" --bin "$PRE_SRV" --model "$MODEL" \
      --label "pre_100gpu_c${ctx}_pq2_ub${ub}" -- \
      -ngl 99 -fa on -c "$ctx" -np 1 -t 6 --load-mode none -b "$ub" -ub "$ub" \
      -ctk pq2_0m -ctv pq2_0m -ot "$OT" && break
  done
done

echo ""
echo "=== 3. 100% GPU WITH CUSTOM HEAD (GGML_CUDA_FWHT_MMQ=0 to avoid extra VMM alloc) ==="
python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" \
  --label "cus_100gpu_c4096_pq2_ub64_nommq" --env GGML_CUDA_FWHT_MMQ=0 -- \
  -ngl 99 -fa on -c 4096 -np 1 -t 6 --load-mode none -b 64 -ub 64 \
  -ctk pq2_0m -ctv pq2_0m -ot "$OT" || true

echo ""
echo "=== 4. HIGH-CONTEXT SWEET SPOTS: 8K & 16K & 32K WITH pq2_0m vs q4_0 (Prebuilt vs Custom) ==="
# 8K context: try ngl 65 (only 1 layer on CPU!) with pq2_0m
LD_LIBRARY_PATH="$PRE_LIB" python3 "$HARNESS" --bin "$PRE_SRV" --model "$MODEL" \
  --label "pre_c8k_pq2_ngl65_ub128" --long-prefill -- \
  -ngl 65 -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 \
  -ctk pq2_0m -ctv pq2_0m -ot "$OT" || true

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" \
  --label "cus_c8k_pq2_ngl65_ub128_nommq" --env GGML_CUDA_FWHT_MMQ=0 --long-prefill -- \
  -ngl 65 -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 \
  -ctk pq2_0m -ctv pq2_0m -ot "$OT" || true

# 16K context: try ngl 64 and ngl 63 with pq2_0m
for ngl in 64 63; do
  LD_LIBRARY_PATH="$PRE_LIB" python3 "$HARNESS" --bin "$PRE_SRV" --model "$MODEL" \
    --label "pre_c16k_pq2_ngl${ngl}_ub128" --long-prefill -- \
    -ngl "$ngl" -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 \
    -ctk pq2_0m -ctv pq2_0m -ot "$OT" || true
done

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" \
  --label "cus_c16k_pq2_ngl63_ub128_nommq" --env GGML_CUDA_FWHT_MMQ=0 --long-prefill -- \
  -ngl 63 -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 \
  -ctk pq2_0m -ctv pq2_0m -ot "$OT" || true

# 16K context: Custom vs Prebuilt at ngl 62 q4_0 with FWHT_MMQ=0 vs PREFILL_OPT=0
python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" \
  --label "cus_c16k_q4_ngl62_ub256_nommq" --env GGML_CUDA_FWHT_MMQ=0 --long-prefill -- \
  -ngl 62 -fa on -c 16384 -np 1 -t 6 --load-mode none -b 512 -ub 256 \
  -ctk q4_0 -ctv q4_0 -ot "$OT" || true

# 32K context: pq2_0m long-context preset check!
for ngl in 63 62 61; do
  if LD_LIBRARY_PATH="$PRE_LIB" python3 "$HARNESS" --bin "$PRE_SRV" --model "$MODEL" \
    --label "pre_c32k_pq2_ngl${ngl}_ub128" --long-prefill -- \
    -ngl "$ngl" -fa on -c 32768 -np 1 -t 6 --load-mode none -b 256 -ub 128 \
    -ctk pq2_0m -ctv pq2_0m -ot "$OT"; then
    break
  fi
done
