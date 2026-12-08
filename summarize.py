"""
summarize.py — 실행 결과를 logs/DONE.md 한 장으로 모은다.

  python summarize.py
"""
import json
import os

TAGS = ["base", "lora", "base_aug", "lora_aug"]
KEYS = ["exec_rate", "ssim", "type_acc", "data_f1", "title_acc"]


def load(tag):
    p = os.path.join("results", tag, "summary.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    S = {t: load(t) for t in TAGS}
    have = [t for t in TAGS if S[t]]

    out = ["# Chart2Code 실행 결과 요약", ""]

    out += ["## 지표 비교", "",
            "| model | " + " | ".join(KEYS) + " |",
            "|---" * (len(KEYS) + 1) + "|"]
    for t in have:
        out.append(f"| {t} | " + " | ".join(f"{S[t][k]:.3f}" for k in KEYS) + " |")
    out.append("")

    # LoRA 개선폭
    for clean, aug in (("base", "lora"), ("base_aug", "lora_aug")):
        if S.get(clean) and S.get(aug):
            label = "깨끗한 이미지(test)" if clean == "base" else "열화 이미지(test_aug)"
            out += [f"### {label}: base 대비 LoRA 변화", "",
                    "| 지표 | base | LoRA | 변화 |", "|---|---|---|---|"]
            for k in KEYS:
                d = S[aug][k] - S[clean][k]
                out.append(f"| {k} | {S[clean][k]:.3f} | {S[aug][k]:.3f} | {d:+.3f} |")
            out.append("")

    # 유형별 SSIM (base vs lora)
    if S.get("base") and S.get("lora"):
        types = sorted(S["base"].get("per_type", {}))
        out += ["## 차트 유형별 SSIM (test)", "",
                "| type | n | base | LoRA | 변화 |", "|---|---|---|---|---|"]
        for ty in types:
            b = S["base"]["per_type"].get(ty, {})
            l = S["lora"]["per_type"].get(ty, {})
            if not b or not l:
                continue
            out.append(f"| {ty} | {b['n']} | {b['ssim']:.3f} | {l['ssim']:.3f} | "
                       f"{l['ssim'] - b['ssim']:+.3f} |")
        out.append("")

    # 실행 실패 원인
    out += ["## 주요 실행 실패 원인", ""]
    for t in have:
        errs = S[t].get("top_errors") or []
        txt = ", ".join(f"{e[0]} x{e[1]}" for e in errs) if errs else "없음"
        out.append(f"- **{t}**: {txt}")
    out.append("")

    out += ["## 발표용 산출물", "",
            "- `results\compare\` — table.md, grid.png, per_type.png, loss_curve.png",
            "- `results\compare_aug\` — grid.png, per_type.png (열화 강건성)",
            "- `logs\*.log` — 각 단계 실행 로그",
            ""]

    os.makedirs("logs", exist_ok=True)
    with open(os.path.join("logs", "DONE.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
