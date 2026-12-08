# Chart2Code 실행 결과 요약

## 지표 비교

| model | exec_rate | ssim | type_acc | data_f1 | title_acc |
|---|---|---|---|---|---|
| base | 0.900 | 0.519 | 0.885 | 0.711 | 0.970 |
| lora | 0.950 | 0.886 | 0.960 | 0.876 | 0.960 |
| base_aug | 0.880 | 0.509 | 0.875 | 0.658 | 0.945 |
| lora_aug | 0.955 | 0.864 | 0.955 | 0.814 | 0.955 |

### 깨끗한 이미지(test): base 대비 LoRA 변화

| 지표 | base | LoRA | 변화 |
|---|---|---|---|
| exec_rate | 0.900 | 0.950 | +0.050 |
| ssim | 0.519 | 0.886 | +0.367 |
| type_acc | 0.885 | 0.960 | +0.075 |
| data_f1 | 0.711 | 0.876 | +0.165 |
| title_acc | 0.970 | 0.960 | -0.010 |

### 열화 이미지(test_aug): base 대비 LoRA 변화

| 지표 | base | LoRA | 변화 |
|---|---|---|---|
| exec_rate | 0.880 | 0.955 | +0.075 |
| ssim | 0.509 | 0.864 | +0.355 |
| type_acc | 0.875 | 0.955 | +0.080 |
| data_f1 | 0.658 | 0.814 | +0.156 |
| title_acc | 0.945 | 0.955 | +0.010 |

## 차트 유형별 SSIM (test)

| type | n | base | LoRA | 변화 |
|---|---|---|---|---|
| area | 17 | 0.607 | 0.961 | +0.354 |
| bar | 19 | 0.534 | 0.909 | +0.375 |
| barh | 14 | 0.556 | 0.998 | +0.443 |
| errorbar | 26 | 0.581 | 0.963 | +0.382 |
| grouped_bar | 24 | 0.412 | 0.985 | +0.574 |
| line | 19 | 0.515 | 0.883 | +0.368 |
| pie | 22 | 0.724 | 0.902 | +0.178 |
| scatter | 19 | 0.307 | 0.491 | +0.184 |
| stacked_bar | 17 | 0.412 | 0.901 | +0.489 |
| step | 23 | 0.526 | 0.853 | +0.327 |

## 주요 실행 실패 원인

- **base**: SyntaxError x9, ValueError x6, TypeError x3, OSError x2
- **lora**: SyntaxError x8, ValueError x2
- **base_aug**: SyntaxError x9, ValueError x6, TypeError x6, OSError x2, NameError x1
- **lora_aug**: SyntaxError x9

## 발표용 산출물

- `results\compare\` — table.md, grid.png, per_type.png, loss_curve.png
- `results\compare_aug\` — grid.png, per_type.png (열화 강건성)
- `logs\*.log` — 각 단계 실행 로그

