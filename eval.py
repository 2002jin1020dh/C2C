"""
eval.py — 생성 코드 실행 기반 평가

  # 베이스라인(제로샷)
  python eval.py --data data --split test --tag base
  # LoRA
  python eval.py --data data --split test --tag lora --adapter runs/qwen3vl4b_lora/final_adapter
  # 열화(스캔/압축) 이미지 강건성
  python eval.py --data data --split test_aug --tag lora_aug --adapter runs/.../final_adapter

지표
  exec_rate  : 생성 코드가 에러 없이 실행되어 그림이 나온 비율
  ssim       : 원본 렌더 vs 생성코드 렌더 구조 유사도 (실패 시 0)
  type_acc   : 차트 유형(line/bar/pie/...) 일치율
  data_f1    : 데이터 값 일치 F1 (상대오차 5% 이내면 정답)
  title_acc  : 제목 문자열 정확 일치율
"""
import argparse
import json
import os
import re
import time

# transformers 5.x의 Hub 커널(liger)은 triton 의존 → Windows에서 로드 실패. import 전에 끈다.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from common import PROMPT, extract_code, load_image, run_code


# ---------------------------------------------------------------- 코드 기반 지표
# stacked 판정은 bottom= 가 .bar( 호출 '안'에 있을 때만.
# (단순히 "bottom" 문자열을 찾으면 모델이 쓴 plt.text(..., va='bottom') 때문에 bar가 stacked로 오판됨)
_BAR_BOTTOM = re.compile(r"\.bar\((?:[^()]|\([^()]*\))*?\bbottom\s*=", re.S)


def chart_type(code):
    c = code
    if ".pie(" in c:
        return "pie"
    if ".barh(" in c:
        return "barh"
    if ".scatter(" in c:
        return "scatter"
    if "yerr" in c or ".errorbar(" in c:
        return "errorbar"
    if "fill_between(" in c or "stackplot(" in c:
        return "area"
    if ".step(" in c:
        return "step"
    nbar = len(re.findall(r"\.bar\(", c))
    if nbar:
        if _BAR_BOTTOM.search(c):
            return "stacked_bar"
        return "grouped_bar" if nbar >= 2 else "bar"
    if ".plot(" in c:
        return "line"
    return "unknown"


_LIST = re.compile(r"\[([-+0-9eE., ]+)\]")


def numbers(code):
    out = []
    for m in _LIST.findall(code):
        for t in m.split(","):
            t = t.strip()
            try:
                out.append(float(t))
            except ValueError:
                pass
    return out


def data_f1(gt, pred, tol=0.05):
    g, p = numbers(gt), numbers(pred)
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    # 파이 차트는 그림에서 '비율'만 관측 가능 → 원값(12, 30)과 퍼센트(16.3%)를 공정 비교하려면 정규화
    if chart_type(gt) == "pie":
        sg, sp = sum(g), sum(p)
        if sg > 0 and sp > 0:
            g, p = [x / sg for x in g], [y / sp for y in p]
    used = [False] * len(p)
    tp = 0
    for x in g:
        for j, y in enumerate(p):
            if not used[j] and abs(x - y) <= tol * max(abs(x), 1e-6):
                used[j] = True
                tp += 1
                break
    prec, rec = tp / len(p), tp / len(g)
    return 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)


def title(code):
    m = re.search(r"set_title\(\s*(['\"])(.*?)\1", code) or re.search(r"plt\.title\(\s*(['\"])(.*?)\1", code)
    return m.group(2) if m else None


def img_ssim(a_path, b_path):
    a = np.asarray(Image.open(a_path).convert("L").resize((320, 240)), dtype=np.float32)
    b = np.asarray(Image.open(b_path).convert("L").resize((320, 240)), dtype=np.float32)
    return float(ssim_fn(a, b, data_range=255))


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--no_4bit", action="store_true")
    a = ap.parse_args()

    out_dir = os.path.join("results", a.tag)
    os.makedirs(os.path.join(out_dir, "renders"), exist_ok=True)

    processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "left"  # 배치 생성은 왼쪽 패딩
    kw = {}
    if not a.no_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, **kw)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    dev = next(model.parameters()).device

    with open(os.path.join(a.data, f"{a.split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f][: a.n]

    # 원본(정답) 렌더 = 데이터셋 이미지의 깨끗한 버전
    def gt_png(r):
        return os.path.join(a.data, r["image"].replace(f"/{a.split}/", "/" + a.split.replace("_aug", "") + "/"))

    results = []
    t0 = time.time()
    for s in range(0, len(rows), a.bs):
        chunk = rows[s:s + a.bs]
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
                for _ in chunk]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        imgs = [load_image(os.path.join(a.data, r["image"])) for r in chunk]
        enc = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False)
        outs = processor.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

        for r, raw in zip(chunk, outs):
            code = extract_code(raw)
            png = os.path.join(out_dir, "renders", f"{r['id']}.png")
            ok, err = run_code(code, png)
            gt = gt_png(r)
            rec = {
                "id": r["id"], "type": r["type"], "pred_type": chart_type(code),
                "exec": ok, "error": err,
                "ssim": img_ssim(gt, png) if ok else 0.0,
                "data_f1": data_f1(r["code"], code),
                "title_ok": title(r["code"]) == title(code),
                "gen_chars": len(raw), "truncated": "```" in raw and raw.count("```") % 2 == 1,
                "pred_code": code,
            }
            rec["type_ok"] = rec["pred_type"] == rec["type"]
            results.append(rec)
        done = len(results)
        print(f"[{done}/{len(rows)}] exec={np.mean([x['exec'] for x in results]):.3f} "
              f"ssim={np.mean([x['ssim'] for x in results]):.3f} "
              f"({(time.time() - t0) / done:.1f}s/sample)", flush=True)

    with open(os.path.join(out_dir, "results.jsonl"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def m(key, rs):
        return round(float(np.mean([float(x[key]) for x in rs])), 4) if rs else None

    summary = {"tag": a.tag, "split": a.split, "n": len(results), "adapter": a.adapter,
               "exec_rate": m("exec", results), "ssim": m("ssim", results),
               "type_acc": m("type_ok", results), "data_f1": m("data_f1", results),
               "title_acc": m("title_ok", results), "per_type": {}}
    for t in sorted({r["type"] for r in results}):
        rs = [r for r in results if r["type"] == t]
        summary["per_type"][t] = {"n": len(rs), "exec": m("exec", rs), "ssim": m("ssim", rs),
                                  "data_f1": m("data_f1", rs)}
    from collections import Counter
    summary["top_errors"] = Counter(r["error"].split(":")[0] for r in results if not r["exec"]).most_common(8)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_type"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
