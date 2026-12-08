"""
compare.py — 발표용 비교 자료 생성
  python compare.py --data data --split test --tags base lora --n 8

출력 (results/compare/)
  table.md         : 지표 비교표 (마크다운)
  grid.png         : [정답 | base | lora] 나란히 비교 이미지
  per_type.png     : 차트 유형별 SSIM 막대그래프
  loss_curve.png   : 학습/검증 loss 곡선 (--log 지정 시)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tags", nargs="+", default=["base", "lora"],
                    help="비교 그리드·유형별 그래프에 쓸 태그 (같은 split 이어야 함)")
    ap.add_argument("--table_tags", nargs="*", default=None,
                    help="표에만 넣을 태그 (기본: --tags). 예: base lora base_aug lora_aug")
    ap.add_argument("--out", default="results/compare", help="출력 폴더")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--log", default=None, help="runs/.../log_history.json")
    a = ap.parse_args()
    od = a.out
    os.makedirs(od, exist_ok=True)

    table_tags = a.table_tags or a.tags
    S = {t: json.load(open(f"results/{t}/summary.json", encoding="utf-8"))
         for t in dict.fromkeys(list(a.tags) + list(table_tags))}
    keys = ["exec_rate", "ssim", "type_acc", "data_f1", "title_acc"]
    lines = ["| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for t in table_tags:
        lines.append(f"| {t} | " + " | ".join(f"{S[t][k]:.3f}" for k in keys) + " |")
    open(f"{od}/table.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # 유형별 SSIM
    types = sorted(S[a.tags[0]]["per_type"])
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(a.tags)
    for i, t in enumerate(a.tags):
        ax.bar([j + i * w for j in range(len(types))],
               [S[t]["per_type"].get(ty, {}).get("ssim", 0) for ty in types], w, label=t)
    ax.set_xticks([j + w * (len(a.tags) - 1) / 2 for j in range(len(types))])
    ax.set_xticklabels(types, rotation=30)
    ax.set_ylabel("SSIM")
    ax.set_title("SSIM by chart type")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{od}/per_type.png", dpi=150)
    plt.close()

    # 비교 그리드
    R = {t: {json.loads(l)["id"]: json.loads(l) for l in open(f"results/{t}/results.jsonl", encoding="utf-8")} for t in a.tags}
    ids = list(R[a.tags[0]])[: a.n]
    W, H = 320, 240
    cols = 1 + len(a.tags)
    grid = Image.new("RGB", (W * cols, (H + 20) * len(ids)), "white")
    d = ImageDraw.Draw(grid)
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.data, f"{a.split}.jsonl"), encoding="utf-8")}
    for r, iid in enumerate(ids):
        y = r * (H + 20)
        gt = Image.open(os.path.join(a.data, rows[iid]["image"])).convert("RGB").resize((W, H))
        grid.paste(gt, (0, y + 20))
        d.text((5, y + 4), f"GT ({rows[iid]['type']})", fill="black")
        for c, t in enumerate(a.tags, 1):
            rec = R[t][iid]
            p = f"results/{t}/renders/{iid}.png"
            if rec["exec"] and os.path.exists(p):
                grid.paste(Image.open(p).convert("RGB").resize((W, H)), (c * W, y + 20))
                d.text((c * W + 5, y + 4), f"{t}  SSIM={rec['ssim']:.2f}  F1={rec['data_f1']:.2f}", fill="black")
            else:
                d.text((c * W + 5, y + 4), f"{t}  EXEC FAIL: {rec['error'][:30]}", fill="red")
    grid.save(f"{od}/grid.png")

    if a.log:
        L = json.load(open(a.log, encoding="utf-8"))
        tr = [(x["step"], x["loss"]) for x in L if "loss" in x]
        ev = [(x["step"], x["eval_loss"]) for x in L if "eval_loss" in x]
        fig, ax = plt.subplots(figsize=(6, 4))
        if tr:
            ax.plot(*zip(*tr), label="train")
        if ev:
            ax.plot(*zip(*ev), "o-", label="val")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title("QLoRA training loss")
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{od}/loss_curve.png", dpi=150)
    print("saved to", od)


if __name__ == "__main__":
    main()
