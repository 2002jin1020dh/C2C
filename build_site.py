"""
build_site.py — 시연용 웹페이지(web/index.html) 생성

  python build_site.py

web/template.html 의 /*__DATA__*/ 자리에 선정 샘플의 이미지(base64)·코드·지표를 넣는다.
이미지는 JPEG로 줄여 넣어 파일 크기를 억제한다.
"""
import base64
import difflib
import io
import json
import os

from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

# ---------------------------------------------------------------- 시연 샘플 (순서 = 발표 흐름)
PICKS = [
    dict(id="test_00102", why="LoRA 코드가 정답과 한 글자도 다르지 않음",
         note="LoRA가 쓴 코드는 정답 코드와 <b>완전히 동일</b>하다. 6개 카테고리 × 3개 시리즈 "
              "<b>18개 값</b>을 전부 맞혔고, 색 이름 3개(goldenrod · tab:gray · navy), 범례 위치 "
              "<code>loc='upper left'</code>, x축 라벨 30도 회전까지 일치한다. "
              "200장 중 <b>23장</b>에서 이런 완전 일치가 나왔다."),
    dict(id="test_00001", why="base는 영역차트를 꺾은선으로 오인식",
         note="base는 <code>plt.plot</code>으로 그려 <b>색칠된 영역을 통째로 빼먹었다</b>. "
              "LoRA는 <code>fill_between</code>으로 area를 재현했고, 정답과 다른 곳은 범례 이름 "
              "(<code>'2026'</code> → <code>'Group A'</code>) 한 군데뿐이다. "
              "이 그림은 범례를 표시하지 않으므로 SSIM은 <b>1.000</b>이 나왔다."),
    dict(id="test_00037", why="base 코드는 실행 자체가 실패",
         note="base 코드는 <b>TypeError</b>로 멈춘다 — <code>range</code> 객체에 실수를 더하려 했다. "
              "생성된 코드가 그럴듯해 보여도 돌아가지 않는 전형이다. "
              "LoRA는 18개 값을 눈금에서 읽어 <b>1~2 단위 오차</b>로 맞혔다 (143→141, 247→245). SSIM 0.997."),
    dict(id="test_00166", why="base는 가로 막대를 세로로, 테마도 놓침",
         note="base는 가로 막대(<code>barh</code>)를 <b>세로 막대</b>로 그렸고 "
              "<code>fivethirtyeight</code> 테마도 놓쳤다. 값도 46→45, 57→55로 어긋난다. "
              "LoRA는 테마 지정까지 포함해 <b>코드 전체가 정답과 동일</b>하다."),
    dict(id="test_00158", why="파이는 비율만 보이므로 절대값은 못 맞힘",
         note="LoRA는 색 3개와 라벨을 정확히 맞혔지만 값은 36·7·37 대신 <b>31·6·31</b>로 썼다. "
              "파이 차트는 그림에서 <b>비율만 관측 가능</b>하고 절대 크기는 알 수 없기 때문이다 "
              "(그래서 data_f1은 비율로 정규화해 비교한다). 비율이 같으니 SSIM은 0.970. "
              "base는 원본에 없는 범례를 넣고 색을 직접 지어냈다."),
    dict(id="test_00028", why="LoRA도 조금 틀림 — 정직한 사례",
         note="오른쪽 LoRA 코드에서 <b>주황색으로 표시된 1줄</b>이 정답과 다르다. "
              "<code>where='mid'</code>를 <code>'pre'</code>로 써서 계단이 반 칸씩 밀렸고, "
              "범례 이름도 다르다. 값 5개는 모두 정확하다."),
    dict(id="test_00067", why="남은 한계 — scatter에서 LoRA가 실패",
         note="LoRA가 x좌표를 <code>10.1</code>로 <b>끝없이 반복 생성</b>하다 1024 토큰에서 잘렸고, "
              "대괄호가 닫히지 않아 <b>SyntaxError</b>로 실행에 실패했다. "
              "제로샷이 scatter에서 보이던 것과 같은 고장 방식이 LoRA에도 일부 남아 있다. "
              "scatter는 유일하게 LoRA 평균 SSIM이 0.5를 못 넘긴 유형이다 (0.491)."),
    dict(id="test_aug_00118", why="열화 이미지 — 블러·JPEG·회전", degraded=True,
         note="스캔·캡처를 모사한 열화 이미지다 (미세 회전 ±2°, 가우시안 블러, JPEG 품질 30~70). "
              "base는 <code>title()</code> 인자를 빠뜨려 실행에 실패했지만, LoRA는 흐릿한 눈금에서 "
              "네 자리 수를 읽어내 <b>SSIM 0.997</b>로 복원했다 (5413→5409, 4716→4690). "
              "학습셋 30%를 열화 증강한 덕에 LoRA는 열화 이미지에서도 실행률 <b>0.955</b>를 유지한다."),
]

W, H, Q = 600, 450, 84


def b64(path):
    if not path or not os.path.exists(path):
        return None
    im = Image.open(path).convert("RGB").resize((W, H), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=Q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def rows(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def norm(s):
    return [ln.rstrip() for ln in s.strip().splitlines() if ln.strip()]


def main():
    GT = {**rows("data/test.jsonl"), **rows("data/test_aug.jsonl")}
    R = {t: rows(f"results/{t}/results.jsonl") for t in ("base", "lora", "base_aug", "lora_aug")}
    SUM = {t: json.load(open(f"results/{t}/summary.json", encoding="utf-8"))
           for t in ("base", "lora", "base_aug", "lora_aug")}

    samples = []
    for p in PICKS:
        i = p["id"]
        deg = p.get("degraded", False)
        bt, lt = ("base_aug", "lora_aug") if deg else ("base", "lora")
        g, b, l = GT[i], R[bt][i], R[lt][i]

        gt_lines, lo_lines = norm(g["code"]), norm(l["pred_code"])
        exact = gt_lines == lo_lines
        diff = [] if exact else [
            k for k, ln in enumerate(lo_lines)
            if ln not in gt_lines or lo_lines.count(ln) > gt_lines.count(ln)]

        samples.append(dict(
            id=i, type=g["type"], why=p["why"], note=p["note"], degraded=deg, exact=exact,
            gt=dict(img=b64(os.path.join("data", g["image"]))),
            base=dict(img=b64(f"results/{bt}/renders/{i}.png") if b["exec"] else None,
                      ssim=b["ssim"], f1=b["data_f1"], type=b["pred_type"],
                      exec=b["exec"], err=b["error"]),
            lora=dict(img=b64(f"results/{lt}/renders/{i}.png") if l["exec"] else None,
                      ssim=l["ssim"], f1=l["data_f1"], type=l["pred_type"],
                      exec=l["exec"], err=l["error"]),
            code=dict(gt="\n".join(gt_lines), base="\n".join(norm(b["pred_code"])),
                      lora="\n".join(lo_lines)),
            diffLines=diff,
        ))

    n_exact = sum(1 for i, l in R["lora"].items()
                  if l["exec"] and norm(GT[i]["code"]) == norm(l["pred_code"]))

    data = dict(
        tiles=[
            dict(k="SSIM (그림 유사도)", **{"from": f3(SUM['base']['ssim']), "to": f3(SUM['lora']['ssim'])},
                 sub=f"+{SUM['lora']['ssim'] - SUM['base']['ssim']:.3f} · 테스트 200장"),
            dict(k="코드 실행률", **{"from": f3(SUM['base']['exec_rate']), "to": f3(SUM['lora']['exec_rate'])},
                 sub=f"에러 없이 그림이 나온 비율"),
            dict(k="데이터 F1 (값 읽기)", **{"from": f3(SUM['base']['data_f1']), "to": f3(SUM['lora']['data_f1'])},
                 sub="상대오차 5% 이내 일치"),
            dict(k="코드 완전 일치", single=f"{n_exact} / 200",
                 sub="LoRA 코드가 정답과 한 글자도 다르지 않음"),
        ],
        samples=samples,
        metrics=[
            dict(tag="base", label="base (깨끗)", **{k: SUM["base"][k] for k in KEYS}),
            dict(tag="lora", label="LoRA (깨끗)", **{k: SUM["lora"][k] for k in KEYS}),
            dict(tag="base_aug", label="base (열화)", **{k: SUM["base_aug"][k] for k in KEYS}),
            dict(tag="lora_aug", label="LoRA (열화)", **{k: SUM["lora_aug"][k] for k in KEYS}),
        ],
        perType=[dict(type=t, base=SUM["base"]["per_type"][t]["ssim"],
                      lora=SUM["lora"]["per_type"][t]["ssim"])
                 for t in sorted(SUM["base"]["per_type"],
                                 key=lambda t: -(SUM["lora"]["per_type"][t]["ssim"]
                                                 - SUM["base"]["per_type"][t]["ssim"]))],
        footer=("평가는 모두 <b>생성 코드를 실제로 실행</b>한 결과로 계산했다. "
                "SSIM은 흑백 320×240 기준이며 실행 실패는 0점. "
                "학습 데이터는 matplotlib으로 절차적 합성했고 (3,881장, 렌더 실패 0건, train/test 코드 누수 0건), "
                "정답 코드를 예측으로 넣었을 때 다섯 지표가 모두 1.000임을 확인해 지표 구현을 검증했다."),
    )

    tpl = open("web/template.html", encoding="utf-8").read()
    html = tpl.replace("/*__DATA__*/", json.dumps(data, ensure_ascii=False))
    with open("web/index.html", "w", encoding="utf-8") as f:
        f.write(html)
    mb = os.path.getsize("web/index.html") / 1e6
    print(f"web/index.html  {mb:.2f} MB  · 샘플 {len(samples)}개 · 코드 완전 일치 {n_exact}/200")


KEYS = ["exec_rate", "ssim", "type_acc", "data_f1", "title_acc"]


def f3(x):
    return f"{x:.3f}"


if __name__ == "__main__":
    main()
