"""
demo.py — 차트 이미지 한 장으로 직접 돌려보는 데모

  python demo.py                          # 테스트셋에서 무작위 1장
  python demo.py --id test_00042          # 특정 샘플
  python demo.py --image my_chart.png     # 내가 가진 아무 차트 이미지
  python demo.py --models base lora       # base만, lora만, 둘 다 (기본: 둘 다)

하는 일
  1) 이미지를 모델에 넣어 matplotlib 코드를 생성
  2) 생성 코드를 샌드박스에서 실제로 실행해 PNG 렌더
  3) [원본 | base | LoRA] 를 한 장으로 붙여 demo_out/ 에 저장
  4) 생성된 코드를 화면에 출력 (정답 코드가 있으면 지표도 같이)
"""
import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")   # Windows: triton 없는 환경 대비

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from common import PROMPT, extract_code, load_image, run_code

OUT = "demo_out"


def load_model(model_id, adapter=None):
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return proc, model


def generate(proc, model, image, max_new_tokens=1024):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[text], images=[image], return_tensors="pt").to(next(model.parameters()).device)
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    out = proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return extract_code(out), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--adapter", default="runs/qwen3vl4b_lora/final_adapter")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--id", default=None, help="예: test_00042")
    ap.add_argument("--image", default=None, help="직접 가진 차트 이미지 경로")
    ap.add_argument("--models", nargs="+", default=["base", "lora"], choices=["base", "lora"])
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    # ---------------- 입력 고르기
    gt_code, gt_type, name = None, None, None
    if a.image:
        img_path = a.image
        name = os.path.splitext(os.path.basename(img_path))[0]
    else:
        rows = [json.loads(l) for l in open(os.path.join(a.data, f"{a.split}.jsonl"), encoding="utf-8")]
        if a.id:
            match = [r for r in rows if r["id"] == a.id]
            if not match:
                sys.exit(f"[에러] id를 찾을 수 없습니다: {a.id}")
            r = match[0]
        else:
            if a.seed is not None:
                random.seed(a.seed)
            r = random.choice(rows)
        img_path = os.path.join(a.data, r["image"])
        gt_code, gt_type, name = r["code"], r["type"], r["id"]

    print("=" * 70)
    print(f"입력 이미지 : {img_path}")
    if gt_type:
        print(f"정답 유형   : {gt_type}")
    print("=" * 70)

    image = load_image(img_path)

    # ---------------- 모델별 생성 + 실행
    # PIL 기본 폰트는 한글을 못 그리므로 라벨은 영문으로
    panels = [("INPUT (original)", img_path)]
    for tag in a.models:
        adapter = a.adapter if tag == "lora" else None
        if adapter and not os.path.exists(adapter):
            print(f"[건너뜀] 어댑터가 없습니다: {adapter}")
            continue
        print(f"\n[{tag}] 모델 로딩 중...")
        proc, model = load_model(a.model, adapter)
        code, secs = generate(proc, model, image)

        png = os.path.join(OUT, f"{name}_{tag}.png")
        ok, err = run_code(code, png)

        print(f"[{tag}] 생성 {secs:.1f}초 · 실행 {'성공' if ok else '실패: ' + err}")
        print("-" * 70)
        print(code.rstrip())
        print("-" * 70)
        with open(os.path.join(OUT, f"{name}_{tag}.py"), "w", encoding="utf-8") as f:
            f.write(code)

        if gt_code:
            from eval import chart_type, data_f1, title, img_ssim
            s = img_ssim(img_path, png) if ok else 0.0
            print(f"       SSIM={s:.3f}  유형={chart_type(code)}(정답 {gt_type})  "
                  f"data_f1={data_f1(gt_code, code):.3f}  "
                  f"제목일치={title(gt_code) == title(code)}")
            panels.append((f"{tag}  SSIM={s:.3f}", png if ok else None))
        else:
            panels.append((tag, png if ok else None))

        del model, proc
        torch.cuda.empty_cache()

    if gt_code:
        print("\n" + "=" * 70)
        print("정답 코드")
        print("=" * 70)
        print(gt_code.rstrip())

    # ---------------- 나란히 붙이기
    W, H, PAD = 480, 360, 24
    grid = Image.new("RGB", (W * len(panels), H + PAD), "white")
    d = ImageDraw.Draw(grid)
    for i, (label, p) in enumerate(panels):
        if p and os.path.exists(p):
            grid.paste(Image.open(p).convert("RGB").resize((W, H)), (i * W, PAD))
        else:
            d.text((i * W + 10, PAD + H // 2), "EXEC FAILED", fill="red")
        d.text((i * W + 8, 6), label, fill="black")
    side = os.path.join(OUT, f"{name}_compare.png")
    grid.save(side)
    print(f"\n비교 이미지 저장됨 → {side}")
    print(f"생성 코드도 {OUT}\{name}_*.py 로 저장됐습니다.")


if __name__ == "__main__":
    main()
