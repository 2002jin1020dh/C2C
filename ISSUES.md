# 문제 & 해결 기록 (발표 '문제 해결' 항목용)

| # | 단계 | 증상 | 원인 | 해결 |
|---|---|---|---|---|
| 1 | 데이터 생성 | 같은 차트의 한 시리즈가 0처럼 납작하게 렌더링 | 시리즈마다 값 스케일(1~9000)을 독립 샘플링 | 차트 단위로 scale을 1번 뽑고 시리즈는 ×0.6~1.4 변동만 |
| 2 | 데이터 생성 | 같은 seed인데 실행마다 데이터가 달라짐 | `hash(str)`가 PYTHONHASHSEED로 매 실행 랜덤 | split별 고정 정수 오프셋으로 seed 계산 |
| 3 | 환경 | `Qwen3VLVideoProcessor requires the Torchvision library` | 이미지만 쓰지만 프로세서가 비디오 프로세서도 로드 | `torchvision` 설치 (requirements 반영) |
| 4 | 학습 | `TrainingArguments got an unexpected keyword 'warmup_ratio'` | transformers 5.x에서 인자 제거 | 총 스텝 계산 후 `warmup_steps`로 전달 (4.x/5.x 호환) |
| 5 | 학습 | (예방) truncation 시 이미지 토큰 수 불일치 에러 | `<image_pad>`가 잘리면 pixel_values와 개수 불일치 | truncation 끄고 이미지 640×480 고정 → 실측 최대 1,007 토큰으로 max_len 1536 내 안전 |
| 6 | 학습 | (예방) 프롬프트까지 학습되는 문제 | causal LM 기본 라벨 = 전체 토큰 | `<\|im_start\|>assistant\n` 이후만 라벨, 나머지 -100 (디코드로 검증: 1,007토큰 중 652개만 학습) |
| 7 | 평가 | 파이 차트 data_f1이 그림이 맞아도 0 | 그림에선 비율만 관측 가능, 정답은 원값·모델은 % 출력 | 파이는 합=1로 정규화 후 비교 |
| 8 | 평가 | (예방) 생성 코드의 `plt.show()`/무한루프로 평가 멈춤 | 모델 출력은 신뢰 불가 코드 | show/savefig 제거 + 별도 프로세스·20초 타임아웃 |
| 9 | 환경(Windows) | `UnicodeEncodeError: 'cp949'` / 한글 문서 재작성 시 글자 깨짐 | 윈도우 기본 인코딩이 cp949 | 모든 파일 I/O·subprocess에 `encoding="utf-8"` 명시 + `PYTHONUTF8=1` (PowerShell로 한글 파일 편집 시에도 `-Encoding utf8` 필수) |
| 10 | 환경(Windows) | (예방) DataLoader 멈춤/느림 | 윈도우 multiprocessing은 spawn 방식 | Windows에서 `dataloader_num_workers=0` |
| 11 | 환경(Windows) | (예방) `nohup`, `bash` 없음 | 리눅스 전용 명령 | `run_all.bat` 별도 제공 |
| 12 | 환경(Windows) | 모델 로드 중 `ModuleNotFoundError: No module named 'triton'` (liger-kernels) | transformers 5.x가 기본으로 Hub 커널을 kernelize → liger가 triton 의존, triton은 Windows 미지원 | transformers import **전에** `USE_HUB_KERNELS=NO` 설정 (train_lora.py/eval.py 상단 + run_all.bat) |
| 13 | 환경(Windows) | OOM 완화책 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`가 무시됨 (`expandable_segments not supported on this platform`) | 해당 할당자 옵션은 Linux 전용 | Windows에서는 단편화 완화 대신 배치를 줄여야 함 → OOM 시 `--bs 1 --accum 16` (실효 배치 16 유지) |
| 14 | 평가 | base 평가에서 정상적인 bar 차트 10건이 `stacked_bar`로 오판정 (type_acc 과소평가) | `chart_type()`이 코드에 `"bottom"` 문자열만 있으면 stacked로 분류 → 모델이 막대 값 표시에 쓴 `plt.text(..., va='bottom')`에 걸림. 정답 코드엔 이 패턴이 없어 self-test(모두 1.000)로는 못 잡음 | `bottom=`이 `.bar(` 호출 **안**에 있을 때만 stacked로 판정하도록 교체. 저장된 `pred_code`로 재채점(`rescore.py`) → base type_acc 0.835→0.885 |
| 15 | 평가 | scatter 5건이 실행 실패 + 유형 `unknown` | 제로샷 모델이 x값 리스트를 끝없이 반복 생성(degenerate repetition) → `max_new_tokens=1024`에서 잘려 `.scatter()` 호출까지 도달 못 함 | 잘림 여부를 `truncated` 필드로 기록해 분석에 활용. LoRA 학습으로 출력 길이가 정답 분포(평균 499자)에 맞춰지는지 확인 |

| 16 | 환경(Windows) | 로그 실시간 확인용 `watch.bat` 실행 시 `'hell'은(는) 내부 또는 외부 명령...` | `.bat` 안에서 `powershell -Command`를 캐럿(`^`)으로 여러 줄 이어 쓸 때, 따옴표와 섞이면 cmd가 명령을 중간에서 쪼갬 | 로직을 `watch.ps1`로 분리하고 `.bat`은 호출만 하는 한 줄짜리 래퍼로 |
| 17 | 환경(Windows) | `watch.ps1`의 한글 안내문이 `?곕씪媛??以?`처럼 깨짐 | Windows PowerShell 5.1은 **BOM 없는 `.ps1`을 ANSI(cp949)로 읽음** | 스크립트를 UTF-8 **BOM 포함**으로 저장 + 화면 출력 문구는 영문으로, `[Console]::OutputEncoding`도 UTF-8 고정 |
| 18 | 환경(Windows) | 로그 추적 스크립트가 파일을 한 번도 못 읽고 조용히 빈 화면만 보여줌 (에러 메시지도 없음) | `New-Object System.IO.FileStream($f, ..., [FileShare]::ReadWrite -bor [FileShare]::Delete)` — 인자 목록 안의 `-bor`를 PowerShell이 **New-Object의 파라미터 이름**으로 해석 → 매번 예외 → `catch`가 삼킴 | `-bor` 결과를 변수에 먼저 담아 전달. 더불어 `catch`에서 조용히 넘기지 말고 `Write-Verbose`로 원인을 남기도록 수정 |

| 19 | 평가 | LoRA 모델의 실행 실패 8건이 `SyntaxError: '[' was never closed` 인데 `truncated` 플래그는 전부 False | `truncated` 판정이 **코드펜스(```)가 홀수 개인지**로만 되어 있었음. LoRA 학습 후 모델이 펜스 없이 코드만 출력하게 바뀌어서, 실제로 `max_new_tokens`에서 잘려도 플래그가 안 잡힘 (제로샷 base는 펜스를 쓰므로 5건 정상 검출) | 잘림 판정을 펜스에 의존하지 말고 `생성 토큰 수 == max_new_tokens` 로 직접 판정해야 함. 현재 결과는 생성 길이(1,107자 vs LoRA 평균 517자)와 반복 패턴으로 수동 확인 |

> 로컬 실행 중 생기는 에러도 여기에 계속 추가하세요 (사소한 것도 10점 항목에 포함됨).
