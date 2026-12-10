#!/usr/bin/env bash
set -u
export LD_LIBRARY_PATH="/home/anon/bio-dome/lib/python3.14/site-packages/nvidia/cu13/lib:$HOME/bonsai/bin/prebuilt:${LD_LIBRARY_PATH:-}"
SRV="$HOME/bonsai/bin/prebuilt/llama-server"
MODEL="$HOME/bonsai/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
HARNESS="$HOME/bonsai/scripts/bench_server.py"

echo "=== A. NO-MTP MAX OFFLOAD (ub=128) ==="
python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "nomtp_c16k_ngl63_ub128" --long-prefill -- \
  -ngl 63 -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
  -ot "(token_embd\.weight|blk\.64\..*)=CPU" || true

python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "nomtp_c8k_ngl64_ub128" --long-prefill -- \
  -ngl 64 -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
  -ot "(token_embd\.weight|blk\.64\..*)=CPU" || true

python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "nomtp_c8k_ngl65_ub128" --long-prefill -- \
  -ngl 65 -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
  -ot "(token_embd\.weight|blk\.64\..*)=CPU" || true

echo ""
echo "=== B. MTP ON @ 16K CTX (sweep n_max=3, 2, 1 at max fitting ngl) ==="
# n_max=3 needs ~628 MiB extra -> try ngl 56, 55, 54
for ngl in 56 55 54; do
  if python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "mtp_n3_p0_c16k_ngl${ngl}" --long-prefill -- \
    -ngl "$ngl" -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
    -ot "token_embd\.weight=CPU" \
    --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0; then
    break
  fi
done

# n_max=2 needs ~488 MiB extra -> try ngl 58, 57, 56
for ngl in 58 57 56; do
  if python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "mtp_n2_p0_c16k_ngl${ngl}" --long-prefill -- \
    -ngl "$ngl" -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
    -ot "token_embd\.weight=CPU" \
    --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 2 --spec-draft-p-min 0; then
    break
  fi
done

# n_max=1 needs ~353 MiB extra -> try ngl 60, 59, 58
for ngl in 60 59 58; do
  if python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "mtp_n1_p0_c16k_ngl${ngl}" --long-prefill -- \
    -ngl "$ngl" -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
    -ot "token_embd\.weight=CPU" \
    --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 1 --spec-draft-p-min 0; then
    break
  fi
done

echo ""
echo "=== C. WILD IDEA: MTP ON with blk.64 on CPU (frees 228 MiB for +3 main GPU layers!) ==="
for ngl in 59 58 57; do
  if python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "mtp_n3_b64cpu_c16k_ngl${ngl}" --long-prefill -- \
    -ngl "$ngl" -fa on -c 16384 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
    -ot "(token_embd\.weight|blk\.64\..*)=CPU" \
    --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0; then
    break
  fi
done

echo ""
echo "=== D. MTP ON @ 8K CTX (n_max=3) ==="
for ngl in 58 57 56; do
  if python3 "$HARNESS" --bin "$SRV" --model "$MODEL" --label "mtp_n3_p0_c8k_ngl${ngl}" --long-prefill -- \
    -ngl "$ngl" -fa on -c 8192 -np 1 -t 6 --load-mode none -b 256 -ub 128 -ctk q4_0 -ctv q4_0 \
    -ot "token_embd\.weight=CPU" \
    --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0; then
    break
  fi
done
