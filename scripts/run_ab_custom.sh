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

echo "=== 1. LLAMA-BENCH A/B: Prebuilt (b12232) vs Custom (HEAD 9470eb9 sm_89+zen4) ==="
echo "--- Prebuilt (b12232) ---"
LD_LIBRARY_PATH="$PRE_LIB" "$PRE_BENCH" -m "$MODEL" -p 512 -n 64 -r 3 -t 6 -fa 1 -lm none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 -ot '(token_embd\.weight|blk\.64\..*)=CPU' -ngl 62,64,65 -o md

echo ""
echo "--- Custom (HEAD 9470eb9 sm_89+zen4, PREFILL_OPT=1 default) ---"
"$CUS_BENCH" -m "$MODEL" -p 512 -n 64 -r 3 -t 6 -fa 1 -lm none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 -ot '(token_embd\.weight|blk\.64\..*)=CPU' -ngl 62,64,65 -o md

echo ""
echo "--- Custom (PREFILL_OPT=0 ablation @ ngl 64) ---"
GGML_CUDA_PREFILL_OPT=0 "$CUS_BENCH" -m "$MODEL" -p 512 -n 64 -r 3 -t 6 -fa 1 -lm none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 -ot '(token_embd\.weight|blk\.64\..*)=CPU' -ngl 64 -o md

echo ""
echo "--- Custom (Pure CPU ngl=0 Zen4 AVX-512 vs prebuilt 2.39 t/s) ---"
"$CUS_BENCH" -m "$MODEL" -p 512 -n 64 -r 2 -t 6 -fa 1 -lm none -b 256 -ub 128 -ngl 0 -o md

echo ""
echo "=== 2. LLAMA-SERVER A/B: Custom vs Prebuilt + KV Quant (q4_0 vs pq2_0m vs q8_0) ==="
LD_LIBRARY_PATH="$PRE_LIB" python3 "$HARNESS" --bin "$PRE_SRV" --model "$MODEL" --label "pre_c16k_q4_ngl62" --long-prefill -- \
  -ngl 62 -fa on -c 16384 -np 1 -t 6 --load-mode none -b 512 -ub 256 -ctk q4_0 -ctv q4_0 -ot '(token_embd\.weight|blk\.64\..*)=CPU' || true

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_c16k_q4_ngl62_ub256" --long-prefill -- \
  -ngl 62 -fa on -c 16384 -np 1 -t 6 --load-mode none -b 512 -ub 256 -ctk q4_0 -ctv q4_0 -ot '(token_embd\.weight|blk\.64\..*)=CPU' || true

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_c16k_pq2_ngl64_ub128" --long-prefill -- \
  -ngl 64 -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk pq2_0m -ctv pq2_0m -ot '(token_embd\.weight|blk\.64\..*)=CPU' || true

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_c16k_pq2_ngl63_ub256" --long-prefill -- \
  -ngl 63 -fa on -c 16384 -np 1 -t 6 --load-mode none -b 512 -ub 256 -ctk pq2_0m -ctv pq2_0m -ot '(token_embd\.weight|blk\.64\..*)=CPU' || true

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_c8k_q4_ngl64_ub128" --long-prefill -- \
  -ngl 64 -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 -ot '(token_embd\.weight|blk\.64\..*)=CPU' || true

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_c8k_pq2_ngl65_ub128" --long-prefill -- \
  -ngl 65 -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk pq2_0m -ctv pq2_0m -ot '(token_embd\.weight|blk\.64\..*)=CPU' || true

python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_c8k_pq2_ngl64_ub256" --long-prefill -- \
  -ngl 64 -fa on -c 8192 -np 1 -t 6 --load-mode none -b 512 -ub 256 -ctk pq2_0m -ctv pq2_0m -ot '(token_embd\.weight|blk\.64\..*)=CPU' || true

echo ""
echo "=== 3. MTP BEST-CASE SHOT ON CUSTOM HEAD (PR#310 + LLAMA_MTP_CHAIN=1 + LEAN + pq2_0m) ==="
for ngl in 58 57 56; do
  if python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_mtp_chain_n2_c16k_pq2_ngl${ngl}" \
    --env LLAMA_MTP_CHAIN=1 --env LLAMA_MTP_PREFILL_LEAN=1 --long-prefill -- \
    -ngl "$ngl" -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk pq2_0m -ctv pq2_0m \
    -ot 'token_embd\.weight=CPU' --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 2 --spec-draft-p-min 0; then
    break
  fi
done

for ngl in 59 58 57; do
  if python3 "$HARNESS" --bin "$CUS_SRV" --model "$MODEL" --label "cus_mtp_chain_n2_c8k_pq2_ngl${ngl}" \
    --env LLAMA_MTP_CHAIN=1 --env LLAMA_MTP_PREFILL_LEAN=1 --long-prefill -- \
    -ngl "$ngl" -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk pq2_0m -ctv pq2_0m \
    -ot 'token_embd\.weight=CPU' --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 2 --spec-draft-p-min 0; then
    break
  fi
done
