"""
gen_data.py — 합성 (차트 이미지, matplotlib 코드) 데이터셋 생성기

파이프라인
  1) 랜덤 차트 사양(유형·데이터·스타일) 샘플링
  2) 사양 → 사람이 읽기 좋은 matplotlib 코드 문자열 생성 (데이터는 리터럴로 박음)
  3) 코드를 실제로 실행해 PNG 렌더링 (실행 실패 샘플은 자동 폐기)
  4) (선택) 테스트셋에 스캔/압축 열화 증강
  5) JSONL로 저장 : {"id", "image", "code", "type", "split"}

사용 예
  python gen_data.py --out data --n_train 3000 --n_val 200 --n_test 200 --workers 8
"""
import argparse
import io
import json
import os
import random
import textwrap
from multiprocessing import Pool

import numpy as np

# ---------------------------------------------------------------- 어휘 / 스타일 풀
CATS = {
    "month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "quarter": ["Q1", "Q2", "Q3", "Q4"],
    "year": [str(y) for y in range(2012, 2027)],
    "city": ["Seoul", "Busan", "Incheon", "Daegu", "Daejeon", "Gwangju", "Ulsan", "Suwon"],
    "product": ["Alpha", "Beta", "Gamma", "Delta", "Omega", "Sigma", "Kappa", "Zeta"],
    "model": ["ResNet", "ViT", "Swin", "ConvNeXt", "DeiT", "EffNet", "MobileNet", "RegNet"],
    "fruit": ["Apple", "Banana", "Cherry", "Grape", "Mango", "Peach", "Pear", "Kiwi"],
    "dept": ["Sales", "R&D", "HR", "Ops", "Finance", "Legal", "IT", "Support"],
}
SERIES_NAMES = ["Group A", "Group B", "Group C", "Group D", "Train", "Val", "Test",
                "2024", "2025", "2026", "Baseline", "Ours", "Online", "Offline"]
TITLES = ["Monthly Revenue", "Sales by Region", "Model Accuracy", "User Growth",
          "Energy Consumption", "Temperature Trend", "Market Share", "Survey Results",
          "Production Volume", "Error Rate", "Website Traffic", "Budget Allocation",
          "Response Time", "Customer Satisfaction", "Inference Latency", "Rainfall"]
YLABELS = ["Revenue ($M)", "Count", "Accuracy (%)", "Users (k)", "kWh", "Temp (°C)",
           "Score", "Units", "Rate (%)", "Visits", "Latency (ms)", "mm"]
XLABELS = ["Month", "Quarter", "Year", "City", "Product", "Model", "Category", "Department"]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown",
          "tab:pink", "tab:gray", "tab:olive", "tab:cyan", "navy", "crimson",
          "darkgreen", "goldenrod", "teal", "slateblue", "coral", "black"]
MARKERS = ["o", "s", "^", "D", "v", "x", "*", "+", None]
LINESTYLES = ["-", "--", "-.", ":"]
LEGEND_LOCS = ["best", "upper left", "upper right", "lower left", "lower right"]
STYLES = [None, None, None, "ggplot", "seaborn-v0_8-whitegrid", "bmh", "fivethirtyeight"]

CHART_TYPES = ["line", "bar", "grouped_bar", "barh", "stacked_bar",
               "scatter", "pie", "area", "errorbar", "step"]


def fmt_list(xs):
    """숫자/문자열 리스트를 파이썬 리터럴로."""
    if isinstance(xs[0], str):
        return "[" + ", ".join(repr(x) for x in xs) + "]"
    return "[" + ", ".join(f"{x:g}" for x in xs) + "]"


def rand_scale(rng):
    return rng.uniform(1, 9) * rng.choice([1, 10, 100, 1000])


def rand_values(rng, n, kind="pos", scale=None):
    # 같은 차트 안의 시리즈는 scale을 공유해야 함 (안 그러면 한 시리즈가 0처럼 납작해짐)
    if scale is None:
        scale = rand_scale(rng)
    scale = scale * rng.uniform(0.6, 1.4)
    if kind == "trend":
        start = rng.uniform(0.2, 1.0) * scale
        slope = rng.uniform(-0.08, 0.15) * scale
        vals = [start + slope * i + rng.gauss(0, 0.08 * scale) for i in range(n)]
        vals = [max(v, 0.05 * scale) for v in vals]
    else:
        vals = [rng.uniform(0.1, 1.0) * scale for _ in range(n)]
    nd = 0 if scale >= 50 else 1
    return [round(v, nd) for v in vals]


def pick_categories(rng, lo=3, hi=8):
    key = rng.choice(list(CATS))
    pool = CATS[key]
    n = rng.randint(min(lo, len(pool)), min(hi, len(pool)))
    if key in ("month", "year", "quarter"):
        s = rng.randint(0, len(pool) - n)
        return key, pool[s:s + n]
    return key, rng.sample(pool, n)


# ---------------------------------------------------------------- 사양 → 코드
def make_code(rng):
    ctype = rng.choice(CHART_TYPES)
    lines = ["import matplotlib.pyplot as plt", "import numpy as np", ""]
    style = rng.choice(STYLES)
    if style:
        lines.append(f"plt.style.use({style!r})")
    lines.append("fig, ax = plt.subplots(figsize=(6.4, 4.8))")

    title = rng.choice(TITLES)
    xlabel, ylabel = rng.choice(XLABELS), rng.choice(YLABELS)
    use_legend = False
    colors = rng.sample(COLORS, 4)
    scale = rand_scale(rng)

    if ctype in ("line", "step", "area"):
        key, cats = pick_categories(rng, 4, 12)
        k = rng.randint(1, 3) if ctype != "area" else rng.randint(1, 2)
        names = rng.sample(SERIES_NAMES, k)
        lines.append(f"x = {fmt_list(cats)}")
        for i in range(k):
            vals = rand_values(rng, len(cats), "trend", scale)
            lines.append(f"y{i + 1} = {fmt_list(vals)}")
        for i in range(k):
            if ctype == "line":
                m = rng.choice(MARKERS)
                ls = rng.choice(LINESTYLES)
                mk = f", marker={m!r}" if m else ""
                lines.append(f"ax.plot(x, y{i + 1}, color={colors[i]!r}, linestyle={ls!r}"
                             f"{mk}, linewidth={rng.choice([1.5, 2, 2.5])}, label={names[i]!r})")
            elif ctype == "step":
                lines.append(f"ax.step(x, y{i + 1}, where={rng.choice(['pre', 'mid', 'post'])!r}, "
                             f"color={colors[i]!r}, label={names[i]!r})")
            else:
                a = rng.choice([0.3, 0.4, 0.5])
                lines.append(f"ax.fill_between(x, y{i + 1}, color={colors[i]!r}, alpha={a}, label={names[i]!r})")
                lines.append(f"ax.plot(x, y{i + 1}, color={colors[i]!r})")
        use_legend = k > 1 or rng.random() < 0.3
        xlabel = key.capitalize()

    elif ctype == "bar":
        key, cats = pick_categories(rng)
        vals = rand_values(rng, len(cats))
        lines.append(f"labels = {fmt_list(cats)}")
        lines.append(f"values = {fmt_list(vals)}")
        if rng.random() < 0.3:
            cl = fmt_list(rng.sample(COLORS, len(cats)) if len(cats) <= len(COLORS) else [colors[0]] * len(cats))
            lines.append(f"bars = ax.bar(labels, values, color={cl})")
        else:
            lines.append(f"bars = ax.bar(labels, values, color={colors[0]!r}, "
                         f"edgecolor={rng.choice(['black', 'white', 'none'])!r}, width={rng.choice([0.5, 0.6, 0.8])})")
        if rng.random() < 0.4:
            lines.append("ax.bar_label(bars, padding=2)")
        xlabel = key.capitalize()

    elif ctype == "barh":
        key, cats = pick_categories(rng)
        vals = rand_values(rng, len(cats))
        lines.append(f"labels = {fmt_list(cats)}")
        lines.append(f"values = {fmt_list(vals)}")
        lines.append(f"bars = ax.barh(labels, values, color={colors[0]!r})")
        if rng.random() < 0.4:
            lines.append("ax.bar_label(bars, padding=2)")
        xlabel, ylabel = ylabel, key.capitalize()

    elif ctype in ("grouped_bar", "stacked_bar"):
        key, cats = pick_categories(rng, 3, 6)
        k = rng.randint(2, 3)
        names = rng.sample(SERIES_NAMES, k)
        lines.append(f"labels = {fmt_list(cats)}")
        for i in range(k):
            lines.append(f"y{i + 1} = {fmt_list(rand_values(rng, len(cats), scale=scale))}")
        lines.append("x = np.arange(len(labels))")
        if ctype == "grouped_bar":
            w = {2: 0.35, 3: 0.25}[k]
            lines.append(f"width = {w}")
            for i in range(k):
                off = (i - (k - 1) / 2)
                lines.append(f"ax.bar(x + ({off:g}) * width, y{i + 1}, width, "
                             f"color={colors[i]!r}, label={names[i]!r})")
        else:
            lines.append(f"ax.bar(x, y1, color={colors[0]!r}, label={names[0]!r})")
            lines.append(f"ax.bar(x, y2, bottom=y1, color={colors[1]!r}, label={names[1]!r})")
            if k == 3:
                lines.append("bottom3 = np.array(y1) + np.array(y2)")
                lines.append(f"ax.bar(x, y3, bottom=bottom3, color={colors[2]!r}, label={names[2]!r})")
        lines.append("ax.set_xticks(x)")
        lines.append("ax.set_xticklabels(labels)")
        use_legend = True
        xlabel = key.capitalize()

    elif ctype == "scatter":
        k = rng.randint(1, 3)
        names = rng.sample(SERIES_NAMES, k)
        for i in range(k):
            n = rng.randint(6, 15)
            cx, cy = rng.uniform(0, 80), rng.uniform(0, 80)
            xs = [round(cx + rng.gauss(0, 10), 1) for _ in range(n)]
            ys = [round(cy + rng.gauss(0, 10), 1) for _ in range(n)]
            lines.append(f"x{i + 1} = {fmt_list(xs)}")
            lines.append(f"y{i + 1} = {fmt_list(ys)}")
        for i in range(k):
            m = rng.choice([mm for mm in MARKERS if mm])
            lines.append(f"ax.scatter(x{i + 1}, y{i + 1}, color={colors[i]!r}, marker={m!r}, "
                         f"s={rng.choice([30, 50, 80])}, label={names[i]!r})")
        use_legend = k > 1 or rng.random() < 0.3
        xlabel = rng.choice(["X", "Feature 1", "Height (cm)", "Time (s)"])
        ylabel = rng.choice(["Y", "Feature 2", "Weight (kg)", "Score"])

    elif ctype == "pie":
        key, cats = pick_categories(rng, 3, 6)
        vals = [rng.randint(5, 40) for _ in cats]
        lines.append(f"labels = {fmt_list(cats)}")
        lines.append(f"sizes = {fmt_list(vals)}")
        lines.append(f"colors = {fmt_list(rng.sample(COLORS, len(cats)))}")
        extra = ""
        if rng.random() < 0.6:
            extra += ", autopct='%1.1f%%'"
        if rng.random() < 0.3:
            extra += f", startangle={rng.choice([90, 140])}"
        if rng.random() < 0.3:
            extra += ", wedgeprops={'width': 0.4}"
        lines.append(f"ax.pie(sizes, labels=labels, colors=colors{extra})")
        lines.append("ax.axis('equal')")
        xlabel = ylabel = None

    elif ctype == "errorbar":
        key, cats = pick_categories(rng, 3, 7)
        vals = rand_values(rng, len(cats))
        errs = [round(v * rng.uniform(0.05, 0.2), 1) for v in vals]
        lines.append(f"labels = {fmt_list(cats)}")
        lines.append(f"means = {fmt_list(vals)}")
        lines.append(f"errors = {fmt_list(errs)}")
        if rng.random() < 0.5:
            lines.append(f"ax.bar(labels, means, yerr=errors, capsize=4, color={colors[0]!r})")
        else:
            lines.append(f"ax.errorbar(labels, means, yerr=errors, fmt='o-', capsize=4, color={colors[0]!r})")
        xlabel = key.capitalize()

    lines.append(f"ax.set_title({title!r})")
    if xlabel:
        lines.append(f"ax.set_xlabel({xlabel!r})")
    if ylabel:
        lines.append(f"ax.set_ylabel({ylabel!r})")
    if use_legend:
        lines.append(f"ax.legend(loc={rng.choice(LEGEND_LOCS)!r})")
    if ctype not in ("pie",) and style is None and rng.random() < 0.4:
        lines.append(f"ax.grid(True, linestyle={rng.choice(['--', ':', '-'])!r}, alpha=0.5)")
    if ctype in ("line", "step", "area", "bar", "grouped_bar", "stacked_bar", "errorbar") \
            and len(lines) and rng.random() < 0.25:
        lines.append(f"plt.xticks(rotation={rng.choice([30, 45])})")
    lines.append("plt.tight_layout()")
    return ctype, "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 렌더 / 증강
def render_code(code, out_png, dpi=100):
    """코드를 실행해 PNG로 저장. 성공 여부 반환. (우리가 만든 코드 전용, in-process)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close("all")
    plt.style.use("default")
    try:
        exec(compile(code, "<chart>", "exec"), {"__name__": "__chart__"})
        plt.savefig(out_png, dpi=dpi)
        return True
    except Exception:
        return False
    finally:
        plt.close("all")
        plt.style.use("default")


def degrade(png_path, out_path, rng):
    """스캔/캡처 열화: JPEG 압축 + 약한 블러 + 미세 회전 + 노이즈."""
    from PIL import Image, ImageFilter
    img = Image.open(png_path).convert("RGB")
    if rng.random() < 0.7:
        img = img.rotate(rng.uniform(-2, 2), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 8), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(30, 70))
    Image.open(buf).save(out_path)


def worker(args):
    idx, split, seed, out_dir, aug = args
    rng = random.Random(seed)
    for _ in range(5):  # 렌더 실패 시 재샘플
        ctype, code = make_code(rng)
        rel = f"images/{split}/{idx:05d}.png"
        path = os.path.join(out_dir, rel)
        if render_code(code, path):
            rec = {"id": f"{split}_{idx:05d}", "image": rel, "code": code, "type": ctype, "split": split}
            out = [rec]
            if aug:
                rel2 = f"images/{split}_aug/{idx:05d}.png"
                degrade(path, os.path.join(out_dir, rel2), rng)
                out.append({**rec, "id": f"{split}_aug_{idx:05d}", "image": rel2, "split": split + "_aug"})
            return out
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--train_aug_ratio", type=float, default=0.3,
                    help="학습셋 중 열화 증강을 추가할 비율 (강건성)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    for sub in ["train", "val", "test", "train_aug", "test_aug"]:
        os.makedirs(os.path.join(a.out, "images", sub), exist_ok=True)

    jobs = []
    srng = random.Random(a.seed)
    for split, n in [("train", a.n_train), ("val", a.n_val), ("test", a.n_test)]:
        for i in range(n):
            aug = (split == "test") or (split == "train" and srng.random() < a.train_aug_ratio)
            # 주의: hash(str)는 실행마다 바뀌므로(PYTHONHASHSEED) 고정 오프셋 사용
            off = {"train": 0, "val": 1, "test": 2}[split]
            jobs.append((i, split, a.seed * 10_000_019 + off * 1_000_000 + i, a.out, aug))

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x  # noqa

    recs, fail = [], 0
    with Pool(a.workers) as pool:
        for r in tqdm(pool.imap_unordered(worker, jobs, chunksize=8), total=len(jobs)):
            if not r:
                fail += 1
            recs.extend(r)

    # 중복 코드 제거 (train/test 누수 방지)
    seen, uniq = set(), []
    for r in sorted(recs, key=lambda r: r["id"]):
        key = (r["code"], r["split"].replace("_aug", ""))
        if r["split"].endswith("_aug") or key not in seen:
            seen.add(key)
            uniq.append(r)
    test_codes = {r["code"] for r in uniq if r["split"] == "test"}
    leak = sum(1 for r in uniq if r["split"] == "train" and r["code"] in test_codes)

    by_split = {}
    for r in uniq:
        by_split.setdefault(r["split"], []).append(r)
    # 학습용 jsonl 은 train + train_aug 합침
    files = {"train": by_split.get("train", []) + by_split.get("train_aug", []),
             "val": by_split.get("val", []),
             "test": by_split.get("test", []),
             "test_aug": by_split.get("test_aug", [])}
    for name, rs in files.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    stats = {name: len(rs) for name, rs in files.items()}
    stats["render_fail"] = fail
    stats["train_test_leak"] = leak
    stats["type_dist_train"] = dict(Counter(r["type"] for r in files["train"]))
    stats["avg_code_chars"] = round(float(np.mean([len(r["code"]) for r in files["train"]])), 1)
    with open(os.path.join(a.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
