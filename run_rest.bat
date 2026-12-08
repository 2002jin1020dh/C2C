@echo off
REM Run the remaining pipeline after QLoRA training: LoRA evals -> comparison figures -> summary.
REM Each step writes its own log under logs\. Launch detached so it survives terminal exit.
chcp 65001 > nul
set PYTHONUTF8=1
set USE_HUB_KERNELS=NO
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
cd /d %~dp0

set PY=C:\Users\Admin\miniconda3\envs\chart2code\python.exe
set ADAPTER=runs\qwen3vl4b_lora\final_adapter
if not exist logs mkdir logs

if not exist "%ADAPTER%\adapter_model.safetensors" (
    echo [ERROR] adapter not found: %ADAPTER% > logs\run_rest_status.log
    exit /b 1
)

echo [1/5] eval lora (test)        > logs\run_rest_status.log
"%PY%" eval.py --data data --split test --tag lora --adapter "%ADAPTER%" > logs\eval_lora.log 2>&1
if errorlevel 1 (echo [FAIL] eval_lora >> logs\run_rest_status.log & exit /b 1)

echo [2/5] eval lora_aug (test_aug) >> logs\run_rest_status.log
"%PY%" eval.py --data data --split test_aug --tag lora_aug --adapter "%ADAPTER%" > logs\eval_lora_aug.log 2>&1
if errorlevel 1 (echo [FAIL] eval_lora_aug >> logs\run_rest_status.log & exit /b 1)

echo [3/5] compare (clean)          >> logs\run_rest_status.log
"%PY%" compare.py --data data --split test --tags base lora --table_tags base lora base_aug lora_aug --n 8 --out results/compare --log runs/qwen3vl4b_lora/log_history.json > logs\compare.log 2>&1
if errorlevel 1 (echo [FAIL] compare >> logs\run_rest_status.log & exit /b 1)

echo [4/5] compare (degraded)       >> logs\run_rest_status.log
"%PY%" compare.py --data data --split test_aug --tags base_aug lora_aug --n 8 --out results/compare_aug > logs\compare_aug.log 2>&1
if errorlevel 1 (echo [FAIL] compare_aug >> logs\run_rest_status.log & exit /b 1)

echo [5/5] summary                  >> logs\run_rest_status.log
"%PY%" summarize.py > logs\summarize.log 2>&1
if errorlevel 1 (echo [FAIL] summarize >> logs\run_rest_status.log & exit /b 1)

echo [DONE] all steps finished - see logs\DONE.md >> logs\run_rest_status.log
exit /b 0
