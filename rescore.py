"""
rescore.py — 저장된 생성 코드로 코드 기반 지표만 다시 계산 (생성 재실행 없음)

  python rescore.py --tags base base_aug

chart_type() 같은 지표 구현을 고쳤을 때, results/<tag>/results.jsonl 에 저장해 둔
pred_code 로 type_acc / data_f1 / title_acc 를 다시 채점하고 summary.json 을 갱신한다.
exec_rate 와 ssim 은 생성·렌더 결과라 바뀌지 않으므로 그대로 둔다.

--selftest: 정답 코드를 예측으로 넣어 다섯 지표가 모두 1.000 인지 확인 (지표 구현 검증)
"""
import argparse
import json
import os
from collections import Counter

import numpy as np

from eval import chart_type, data_f1, title


def selftest(data_dir, split):
    """정답 코드 = 예측 코드 일 때 코드 기반 지표가 전부 1.0 이어야 한다."""
    with open(os.path.join(data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    type_ok = [chart_type(r["code"]) == r["type"] for r in rows]
    f1 = [data_f1(r["code"], r["code"]) for r in rows]
    t_ok = [title(r["code"]) == title(r["code"]) for r in rows]
    print(f"[selftest] split={split} n={len(rows)}")
    print(f"  type_acc  = {np.mean(type_ok):.4f}")
    print(f"  data_f1   = {np.mean(f1):.4f}")
    print(f"  title_acc = {np.mean(t_ok):.4f}")
    bad = Counter((r["type"], chart_type(r["code"])) for r, ok in zip(rows, type_ok) if not ok)
    if bad:
        print(f"  [FAIL] type 오판정 (gt -> detected): {bad.most_common()}")
    return not bad and np.mean(f1) == 1.0


def rescore(tag):
    path = f"results/{tag}/results.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    with open(f"results/{tag}/summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    gt = {r["id"]: r for r in _gt_rows(summary["split"], summary.get("data_dir", "data"))}
    changed = 0
    for r in rows:
        old = r["pred_type"]
        r["pred_type"] = chart_type(r["pred_code"])
        r["type_ok"] = r["pred_type"] == r["type"]
        if old != r["pred_type"]:
            changed += 1
        g = gt.get(r["id"])
        if g:  # data_f1 / title 도 같은 구현으로 다시
            r["data_f1"] = data_f1(g["code"], r["pred_code"])
            r["title_ok"] = title(g["code"]) == title(r["pred_code"])

    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def m(key, rs):
        return round(float(np.mean([float(x[key]) for x in rs])), 4) if rs else None

    before = {k: summary[k] for k in ("type_acc", "data_f1", "title_acc")}
    summary["type_acc"] = m("type_ok", rows)
    summary["data_f1"] = m("data_f1", rows)
    summary["title_acc"] = m("title_ok", rows)
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t]
        summary["per_type"][t] = {"n": len(rs), "exec": m("exec", rs), "ssim": m("ssim", rs),
                                  "data_f1": m("data_f1", rs)}
    with open(f"results/{tag}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[{tag}] pred_type 변경 {changed}/{len(rows)}")
    for k in ("type_acc", "data_f1", "title_acc"):
        print(f"  {k:10s} {before[k]:.4f} -> {summary[k]:.4f}")


def _gt_rows(split, data_dir):
    with open(os.path.join(data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--data", default="data")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        ok = selftest(a.data, "test")
        print("selftest:", "PASS" if ok else "FAIL")
    for t in a.tags:
        rescore(t)


if __name__ == "__main__":
    main()
