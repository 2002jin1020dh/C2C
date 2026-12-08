"""학습/평가 공통: 프롬프트, 이미지 로딩, 코드 추출, 안전 실행 렌더러."""
import os
import re
import subprocess
import sys
import tempfile

from PIL import Image

PROMPT = (
    "Reproduce this chart. Write a complete, runnable Python script using matplotlib "
    "that recreates the chart as exactly as possible: chart type, data values, labels, "
    "title, colors, legend and style. Output only the code."
)

# 640x480 → Qwen3-VL(patch16, merge2) 기준 이미지 토큰 20x15 = 300개
IMG_W, IMG_H = 640, 480


def load_image(path):
    im = Image.open(path).convert("RGB")
    if im.size != (IMG_W, IMG_H):
        im = im.resize((IMG_W, IMG_H), Image.BICUBIC)
    return im


_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text):
    """모델 출력에서 코드만 추출 (```python 펜스 / 생각 태그 제거)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = _FENCE.findall(text)
    if m:
        return max(m, key=len)
    if "```" in text:  # 닫히지 않은 펜스 (max_new_tokens 잘림)
        text = text.split("```", 1)[1]
        text = re.sub(r"^(python|py)\s*\n", "", text)
    return text.strip() + "\n"


def sanitize(code):
    """렌더링 방해 요소 제거: show/savefig/close, 백엔드 변경."""
    out = []
    for ln in code.splitlines():
        s = ln.strip()
        if re.match(r"(plt|fig|figure)\.(show|savefig|close)\(", s):
            continue
        if re.match(r"matplotlib\.use\(", s):
            continue
        out.append(ln)
    return "\n".join(out) + "\n"


HARNESS = """
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
__code = open({src!r}, encoding="utf-8").read()
exec(compile(__code, "<generated>", "exec"), {{"__name__": "__main__"}})
fig = plt.gcf()
fig.set_size_inches(6.4, 4.8)
fig.savefig({out!r}, dpi=100)
"""


def run_code(code, out_png, timeout=20):
    """(모델이 생성한) 코드를 별도 프로세스에서 타임아웃과 함께 실행 → PNG. (성공, 에러메시지)"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "gen.py")
        with open(src, "w", encoding="utf-8") as f:
            f.write(sanitize(code))
        h = os.path.join(td, "harness.py")
        with open(h, "w", encoding="utf-8") as f:
            f.write(HARNESS.format(src=src, out=os.path.abspath(out_png)))
        try:
            r = subprocess.run([sys.executable, "-I", h], cwd=td, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode != 0 or not os.path.exists(out_png):
            err = (r.stderr.strip().splitlines() or ["unknown"])[-1]
            return False, err[:200]
        return True, ""
