#!/bin/bash
# Jobs for the final report. Run from the repo root on Nexus: bash jobs.sh [pilot|templates|kivi2|order|qwen3|qwen3x4]
# Each job appends to its own output file and skips (item, condition) pairs already there, so a killed job can be
# resubmitted with the same command. Times are rough estimates for one RTX A5000.

set -euo pipefail
GPU="--gres=gpu:rtxa5000:1"
Q25="--model Qwen/Qwen2.5-7B-Instruct --cot --max-new-tokens 160"
Q3="--model Qwen/Qwen3-8B --cot --max-new-tokens 160"
mkdir -p logs

case "${1:-}" in
  pilot)  # Qwen3-8B with the full cache, 64 items (<30 min). Check two-hop ~ J and few outputs cut off at 160 tokens.
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q3" run_eval.sbatch results/pilot_qwen3_8b_cot.jsonl 2 full nocontext
    ;;

  templates)  # Five template families on Qwen2.5-7B, 320 items (64 per family), with paraphrases (~3-5 h each).
    # Summarize with: python summarize.py results/relations_*_7b_cot.jsonl --by relation
    sbatch $GPU --export=ALL,DATA=data/two_hop_relations.jsonl,EXTRA_ARGS="$Q25 --paraphrases" \
        run_eval.sbatch results/relations_evict_7b_cot.jsonl 2 full rand0.1 rand0.25
    sbatch $GPU --export=ALL,DATA=data/two_hop_relations.jsonl,EXTRA_ARGS="$Q25 --paraphrases" \
        run_eval.sbatch results/relations_kivi_7b_cot.jsonl 2 kivi4 kivi3 kivi2
    ;;

  kivi2)  # kivi2 restoration and kivi4k on all 320 items. Each output file starts with the old 128-item rows for its own
          # conditions, so only the 192 new items run, and the files can be summarized together without double counting.
    seed() {  # seed <old file> <new file> <condition>...: copy the old rows for these conditions into the new file
        [ -f "$2" ] || python3 -c 'import json,sys; c=set(sys.argv[3:]); open(sys.argv[2],"w").writelines(l for l in open(sys.argv[1]) if json.loads(l)["condition"] in c)' "$@"
    }
    A="kivi2+fact1 kivi2+fact1_rnd kivi2+fact2 kivi2+fact2_rnd"
    B="kivi2+both kivi2+both_rnd kivi2+after kivi2+after_rnd"
    seed results/restore_kivi2_7b_cot.jsonl results/restore_kivi2_320a_7b_cot.jsonl $A
    seed results/restore_kivi2_7b_cot.jsonl results/restore_kivi2_320b_7b_cot.jsonl $B
    seed results/int4diag_7b_cot.jsonl results/kivi4k_320_7b_cot.jsonl kivi4k
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q25" run_eval.sbatch results/restore_kivi2_320a_7b_cot.jsonl 10 $A
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q25" run_eval.sbatch results/restore_kivi2_320b_7b_cot.jsonl 10 $B
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q25" run_eval.sbatch results/kivi4k_320_7b_cot.jsonl 10 kivi4k
    ;;

  order)  # Question-order check (only if Jason has not run it): two-hop asked first, 320 items (~3 h).
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q25 --question-order two_hop:hop2:hop1" \
        run_eval.sbatch results/order_7b_cot.jsonl 10 full rand0.25 kivi3
    ;;

  qwen3)  # Qwen3-8B main sweep, 320 items (~5 h each). Run after checking the pilot.
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q3" run_eval.sbatch results/sweep_qwen3_8b_cot_a.jsonl 10 \
        full rand0.1 rand0.25 rand0.5 int8
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q3" run_eval.sbatch results/sweep_qwen3_8b_cot_b.jsonl 10 \
        int4 kivi4 kivi3 kivi2
    ;;

  qwen3x4)  # Same sweep as qwen3, split over 4 jobs to use more GPUs at once (~2-3 h each; longest first).
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q3" run_eval.sbatch results/sweep_qwen3_8b_cot_4.jsonl 10 kivi4 kivi3 kivi2
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q3" run_eval.sbatch results/sweep_qwen3_8b_cot_1.jsonl 10 full rand0.1
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q3" run_eval.sbatch results/sweep_qwen3_8b_cot_2.jsonl 10 rand0.25 rand0.5
    sbatch $GPU --export=ALL,EXTRA_ARGS="$Q3" run_eval.sbatch results/sweep_qwen3_8b_cot_3.jsonl 10 int8 int4
    ;;

  *)
    echo "usage: bash jobs.sh [pilot|templates|kivi2|order|qwen3|qwen3x4]"; exit 1
    ;;
esac
