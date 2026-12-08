#!/usr/bin/env bash
# 전체 파이프라인 한 번에 실행 (RTX 4070 Ti 12GB 기준)
set -e
cd "$(dirname "$0")"

# 1) 데이터 생성 (CPU, 수 분)
python gen_data.py --out data --n_train 3000 --n_val 200 --n_test 200 --workers 8

# 2) 베이스라인(제로샷) 평가
python eval.py --data data --split test     --tag base
python eval.py --data data --split test_aug --tag base_aug

# 3) QLoRA 학습
python train_lora.py --data data --out runs/qwen3vl4b_lora

# 4) LoRA 평가
python eval.py --data data --split test     --tag lora     --adapter runs/qwen3vl4b_lora/final_adapter
python eval.py --data data --split test_aug --tag lora_aug --adapter runs/qwen3vl4b_lora/final_adapter

# 5) 발표용 비교 자료
python compare.py --data data --split test --tags base lora --n 8 --log runs/qwen3vl4b_lora/log_history.json
echo "완료: results/compare 확인"
