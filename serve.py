"""
serve.py — Chart2Code 라이브 데모 서버

  python serve.py                 # http://127.0.0.1:7860
  python serve.py --port 8000
  python serve.py --no-lora       # 어댑터 없이 베이스만 (디버그)

차트 이미지를 드래그해 넣으면
  1) 비전 인코더로 이미지 → 300 시각 토큰
  2) 언어모델이 matplotlib 코드를 토큰 단위로 스트리밍 생성
  3) 생성 코드를 별도 프로세스(20초 제한)에서 실행해 PNG 렌더
  4) 원본과 비교(SSIM 등)
를 브라우저에서 실시간으로 보여준다.

VRAM이 12GB뿐이라 베이스 모델을 한 번만 올리고, PEFT 어댑터를
켰다(LoRA) 껐다(base) 하며 두 모델을 비교한다.
"""
import argparse
import base64
import io
import json
import os
import queue
import tempfile
import threading
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")   # Windows: triton 미지원

import torch
from flask import Flask, Response, request, send_from_directory
from PIL import Image

from common import PROMPT, extract_code, load_image, run_code, IMG_W, IMG_H

APP_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=None)

STATE = {"ready": False, "error": None, "msg": "시작 중", "has_lora": False}
MODEL = {"proc": None, "model": None}
GEN_LOCK = threading.Lock()      # GPU는 한 번에 하나씩


# ---------------------------------------------------------------- 모델
def load_models(model_id, adapter):
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        STATE["msg"] = "프로세서 로딩"
        proc = AutoProcessor.from_pretrained(model_id)
        proc.tokenizer.padding_side = "left"

        STATE["msg"] = "베이스 모델 4bit 로딩 (30초쯤 걸립니다)"
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))

        if adapter and os.path.exists(adapter):
            STATE["msg"] = "LoRA 어댑터 부착"
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            STATE["has_lora"] = True

        model.eval()
        MODEL["proc"], MODEL["model"] = proc, model
        STATE["ready"] = True
        STATE["msg"] = "준비 완료"
        print("[serve] 모델 준비 완료. 브라우저를 여세요.", flush=True)
    except Exception as e:                                  # noqa: BLE001
        STATE["error"] = f"{type(e).__name__}: {e}"
        STATE["msg"] = "로딩 실패"
        print("[serve] 모델 로딩 실패:", e, flush=True)


def stream_generate(image, use_lora, max_new_tokens, on_token):
    """토큰을 하나씩 on_token 으로 흘려보내고, 전체 텍스트를 반환."""
    from transformers import TextIteratorStreamer

    proc, model = MODEL["proc"], MODEL["model"]
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[text], images=[image], return_tensors="pt").to(next(model.parameters()).device)
    n_prompt = int(enc["input_ids"].shape[1])

    streamer = TextIteratorStreamer(proc.tokenizer, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**enc, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer)

    box = {}

    def worker():
        try:
            ctx = model.disable_adapter() if (not use_lora and STATE["has_lora"]) else None
            if ctx is None:
                with torch.no_grad():
                    model.generate(**kw)
            else:
                with ctx, torch.no_grad():
                    model.generate(**kw)
        except Exception as e:                              # noqa: BLE001
            box["err"] = f"{type(e).__name__}: {e}"

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    out = []
    for piece in streamer:
        out.append(piece)
        on_token(piece)
    th.join()
    if "err" in box:
        raise RuntimeError(box["err"])
    return "".join(out), n_prompt


# ---------------------------------------------------------------- 평가 보조
def png_b64(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def img_b64(im, fmt="PNG"):
    buf = io.BytesIO()
    im.save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def compare(gt_path, pred_png, gt_code, pred_code):
    """원본과 생성 결과 비교. 정답 코드가 있으면 코드 기반 지표도."""
    from eval import chart_type, data_f1, title, img_ssim
    out = {"ssim": round(img_ssim(gt_path, pred_png), 3), "type": chart_type(pred_code)}
    if gt_code:
        out["data_f1"] = round(data_f1(gt_code, pred_code), 3)
        out["title_ok"] = title(gt_code) == title(pred_code)
        out["gt_type"] = chart_type(gt_code)
        out["exact"] = ([l.rstrip() for l in gt_code.strip().splitlines() if l.strip()]
                        == [l.rstrip() for l in pred_code.strip().splitlines() if l.strip()])
    return out


# ---------------------------------------------------------------- 라우트
@app.get("/")
def index():
    return send_from_directory(os.path.join(APP_DIR, "web"), "app.html")


@app.get("/api/status")
def status():
    return {"ready": STATE["ready"], "msg": STATE["msg"],
            "error": STATE["error"], "has_lora": STATE["has_lora"]}


@app.get("/api/samples")
def samples():
    """시연용 테스트 샘플 목록 (썸네일 포함)."""
    picks = request.args.get("ids", "").split(",") if request.args.get("ids") else None
    rows = []
    for split in ("test", "test_aug"):
        p = os.path.join("data", f"{split}.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            rows.append(r)
    index = {r["id"]: r for r in rows}
    want = picks or ["test_00102", "test_00001", "test_00037", "test_00166",
                     "test_00158", "test_00028", "test_00067", "test_aug_00118"]
    out = []
    for i in want:
        r = index.get(i)
        if not r:
            continue
        im = Image.open(os.path.join("data", r["image"])).convert("RGB")
        im.thumbnail((190, 150))
        out.append({"id": i, "type": r["type"], "thumb": img_b64(im, "JPEG")})
    return {"samples": out}


def sse(obj):
    return json.dumps(obj, ensure_ascii=False) + "\n"


@app.post("/api/run")
def run():
    """이미지 → 코드 생성 → 실행 → 비교. 진행 상황을 줄 단위 JSON으로 흘려보낸다."""
    body = request.get_json(force=True)
    which = body.get("models") or ["base", "lora"]
    max_new = int(body.get("max_new_tokens", 1024))

    gt_code, gt_label = None, None
    if body.get("sample_id"):
        sid = body["sample_id"]
        split = "test_aug" if sid.startswith("test_aug") else "test"
        for line in open(os.path.join("data", f"{split}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r["id"] == sid:
                src = os.path.join("data", r["image"])
                gt_code, gt_label = r["code"], r["type"]
                break
        else:
            return {"error": f"샘플을 찾을 수 없습니다: {sid}"}, 404
        image = load_image(src)
        gt_path = src
    else:
        raw = body.get("image_b64", "")
        if "," in raw:
            raw = raw.split(",", 1)[1]
        if not raw:
            return {"error": "이미지가 없습니다."}, 400
        im = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        im.resize((IMG_W, IMG_H), Image.BICUBIC).save(tmp.name)
        tmp.close()
        gt_path = tmp.name
        image = load_image(gt_path)

    def gen():
        if not STATE["ready"]:
            yield sse({"ev": "error", "msg": STATE["error"] or STATE["msg"]})
            return
        yield sse({"ev": "input", "image": img_b64(image, "PNG"),
                   "gt_code": gt_code, "gt_type": gt_label,
                   "vision_tokens": (IMG_W // 32) * (IMG_H // 32)})

        with GEN_LOCK:
            for tag in which:
                if tag == "lora" and not STATE["has_lora"]:
                    yield sse({"ev": "skip", "model": tag, "msg": "LoRA 어댑터가 없습니다"})
                    continue
                yield sse({"ev": "gen_start", "model": tag})

                q, done = queue.Queue(), object()
                result = {}

                def produce(tag=tag, result=result):
                    try:
                        txt, npr = stream_generate(image, tag == "lora", max_new, q.put)
                        result["text"], result["n_prompt"] = txt, npr
                    except Exception as e:                   # noqa: BLE001
                        result["err"] = str(e)
                    finally:
                        q.put(done)

                t0 = time.time()
                th = threading.Thread(target=produce, daemon=True)
                th.start()
                while True:
                    item = q.get()
                    if item is done:
                        break
                    yield sse({"ev": "token", "model": tag, "t": item})
                th.join()

                if "err" in result:
                    yield sse({"ev": "error", "model": tag, "msg": result["err"]})
                    continue

                secs = time.time() - t0
                code = extract_code(result["text"])
                yield sse({"ev": "gen_done", "model": tag, "code": code,
                           "secs": round(secs, 1), "n_prompt": result["n_prompt"]})

                yield sse({"ev": "exec_start", "model": tag})
                out_png = os.path.join(tempfile.gettempdir(), f"c2c_{tag}_{int(time.time()*1000)}.png")
                ok, err = run_code(code, out_png)
                payload = {"ev": "exec_done", "model": tag, "ok": ok, "error": err}
                if ok:
                    payload["image"] = png_b64(out_png)
                    try:
                        payload["metrics"] = compare(gt_path, out_png, gt_code, code)
                    except Exception as e:                   # noqa: BLE001
                        payload["metrics_error"] = str(e)
                    try:
                        os.remove(out_png)
                    except OSError:
                        pass
                yield sse(payload)

        yield sse({"ev": "done"})

    return Response(gen(), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--adapter", default="runs/qwen3vl4b_lora/final_adapter")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-lora", action="store_true")
    a = ap.parse_args()

    os.chdir(APP_DIR)
    threading.Thread(target=load_models,
                     args=(a.model, None if a.no_lora else a.adapter), daemon=True).start()

    url = f"http://127.0.0.1:{a.port}"
    print(f"[serve] {url} 를 브라우저에서 여세요. 모델은 백그라운드에서 로딩됩니다.", flush=True)
    app.run(host="127.0.0.1", port=a.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
