# Chart2Code — 차트 이미지를 실행 가능한 matplotlib 코드로 복원하는 VLM QLoRA

- **Foundation model**: Qwen3-VL-4B-Instruct — https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
- **학습**: QLoRA (4bit NF4 + LoRA r=16, α=32, 언어모델 attention/MLP 층만, 비전 인코더 동결)
- **데이터**: 절차적 합성 (차트 사양 → 코드 → 실행 렌더 → 실행 실패 자동 폐기), 10종 차트 유형
- **평가**: 생성 코드를 실제로 실행해 다시 렌더링하고 원본과 비교 (실행률 / SSIM / 유형 / 데이터 F1 / 제목)

## 설치 (Windows, RTX 4070 12GB) — Anaconda Prompt
> 폴더는 한글·공백 없는 경로에 두세요 (예: `C:\work\chart2code`)
```bat
conda create -n chart2code python=3.11 -y
conda activate chart2code
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch, bitsandbytes; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
마지막 줄이 `True NVIDIA GeForce RTX 4070` 이면 준비 완료.

## 한 번에 실행
```bat
run_all.bat > run_all.log 2>&1
```
(Ubuntu에서는 `bash run_all.sh`)

## 단계별 실행
```bash
python gen_data.py --out data --n_train 3000 --n_val 200 --n_test 200 --workers 8   # 수 분
python eval.py --data data --split test --tag base                                   # 제로샷 베이스라인
python train_lora.py --data data --out runs/qwen3vl4b_lora                           # QLoRA 학습
python eval.py --data data --split test --tag lora --adapter runs/qwen3vl4b_lora/final_adapter
python compare.py --data data --split test --tags base lora --n 8 --log runs/qwen3vl4b_lora/log_history.json
```
열화(스캔/JPEG) 강건성: `--split test_aug --tag base_aug` / `lora_aug`

빠른 동작 확인용: `python train_lora.py --data data --limit 32 --max_steps 4 --out runs/debug`

## 출력물
| 경로 | 내용 |
|---|---|
| `data/stats.json` | 샘플 수, 유형 분포, 렌더 실패 수, train/test 코드 누수 수 |
| `runs/.../final_adapter` | LoRA 어댑터 (~70MB) |
| `results/<tag>/summary.json` | 지표 요약 + 유형별 지표 + 주요 실행 에러 |
| `results/compare/table.md, grid.png, per_type.png, loss_curve.png` | 발표용 표·그림 |

## OOM 나면
윈도우는 화면 출력에 VRAM을 0.5~1GB 씀 → `--bs 1 --accum 16` → 그래도 나면 `--rank 8`. 학습 중엔 브라우저·게임 등 GPU 쓰는 앱 종료.

## 파일 구성
- `gen_data.py` 합성 데이터 생성기 · `common.py` 프롬프트/코드추출/샌드박스 실행
- `train_lora.py` QLoRA 학습 · `eval.py` 실행 기반 평가 · `compare.py` 발표 자료
- `rescore.py` 저장된 생성 코드로 재채점 · `summarize.py` 요약 리포트
- `serve.py`, `web/` 실시간 데모 (base ↔ LoRA 전환) · `demo.py` 단건 추론
- `ISSUES.md` 문제·해결 기록 19건
