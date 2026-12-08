@echo off
REM 전체 파이프라인 (Windows, RTX 4070 Ti 12GB) — Anaconda Prompt 에서 실행
chcp 65001 > nul
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
REM transformers 5.x Hub 커널(liger)은 triton 필요 → Windows 미지원이라 끔
set USE_HUB_KERNELS=NO
cd /d %~dp0

python gen_data.py --out data --n_train 3000 --n_val 200 --n_test 200 --workers 8 || goto :err

python eval.py --data data --split test     --tag base     || goto :err
python eval.py --data data --split test_aug --tag base_aug || goto :err

python train_lora.py --data data --out runs\qwen3vl4b_lora || goto :err

python eval.py --data data --split test     --tag lora     --adapter runs\qwen3vl4b_lora\final_adapter || goto :err
python eval.py --data data --split test_aug --tag lora_aug --adapter runs\qwen3vl4b_lora\final_adapter || goto :err

python compare.py --data data --split test --tags base lora --n 8 --log runs\qwen3vl4b_lora\log_history.json || goto :err
echo 완료: results\compare 확인
exit /b 0

:err
echo [에러] 위 단계에서 실패했습니다. 로그를 확인하세요.
exit /b 1
