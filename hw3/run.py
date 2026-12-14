"""Локальный эксперимент. Снимки не покидают компьютер."""
import argparse
import csv
import json
import math
import platform
import random
import statistics as st
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hw2"))
import experiment as hw

SIZES = [512, 448, 384, 320, 256]
LABELS = hw.LABELS
# Сектор определяется по середине видимой вазы по горизонтали.
GROUPS = {
    "LEFT": [6099, 6102, 6103, 6104, 6105],
    "CENTER": [6085, 6086, 6087, 6088, *range(6091, 6099), 6100],
    "RIGHT": [6089, 6090, 6107, 6108, 6109, 6110, 6112, 6114, 6115],
    "NONE": [6111, 6113],
}
PROMPTS = {
    "real": "Which horizontal third (left, center or right) contains the center of the tall cylindrical orange and white checkerboard vase? Reply only LEFT, CENTER, RIGHT, or NONE if absent.",
    "synthetic": hw.PROMPT,
}


def prepare(folder):
    if any(p.suffix.lower() in (".heic", ".heif") for p in folder.iterdir()):
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            sys.exit("Для HEIC выполни python -m pip install pillow-heif")
    samples = []
    for label, numbers in GROUPS.items():
        for number in numbers:
            matches = [p for p in folder.iterdir() if p.stem.upper() == f"IMG_{number}"
                       and p.suffix.lower() in {".jpg", ".jpeg", ".heic", ".heif", ".webp", ".png"}]
            if len(matches) != 1:
                sys.exit(f"IMG_{number}: нужен один файл, найдено {len(matches)}")
            samples.append(("real", matches[0], label))
    samples += [("synthetic", p, label) for p, label in hw.scenes()]
    random.Random(42).shuffle(samples)
    print(Counter((s, y) for s, _, y in samples), flush=True)
    return samples


def read(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def resize(im, side):
    scale = side / max(im.size)
    return im.resize(tuple(round(d * scale) for d in im.size), Image.Resampling.LANCZOS)


def metrics(rows):
    n = len(rows)
    out = {"n": n, "correct": sum(y == a for y, a in rows)}
    out["accuracy"] = out["correct"] / n
    f1 = []
    for c in LABELS:
        tp = rows.count((c, c))
        actual = sum(y == c for y, _ in rows)
        predicted = sum(a == c for _, a in rows)
        out["recall_" + c] = tp / actual if actual else 0
        f1.append(2 * tp / (actual + predicted) if actual + predicted else 0)
    out["macro_f1"] = st.mean(f1)
    out["false_targets"] = sum(y == "NONE" and a in LABELS[:3] for y, a in rows)
    out["invalid"] = sum(a not in LABELS for _, a in rows)
    return out


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def control(samples, out):
    # Контроль без нейросети. Ищем столбец с наибольшим числом оранжевых пикселей.
    import numpy as np
    summary = []
    details = []
    for side in SIZES:
        pairs = []
        for i, (kind, path, label) in enumerate(samples):
            if kind != "real":
                continue
            rgb = np.asarray(resize(read(path), side), dtype=np.int16)
            r, g, b = rgb.transpose(2, 0, 1)
            mask = (r > 110) & (r-g > 45) & (g-b > 12)
            scores = mask.mean(axis=0)
            x = int(scores.argmax())
            answer = LABELS[3*x//len(scores)] if scores[x] >= .04 else "NONE"
            pairs.append((label, answer))
            details.append(dict(side=side, frame=i, label=label, answer=answer))
        summary.append(dict(side=side, **metrics(pairs)))
    save(out / "control.csv", summary)
    save(out / "control_frames.csv", details)


def measure(samples, out, mode):
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    source = str(hw.cached_model())
    model, processor = load(source)
    mx.eval(model.parameters())
    groups = hw.compress(model) if mode == "ptq" else {}
    config = load_config(source)
    prompts = {k: apply_chat_template(processor, config, v, num_images=1)
               for k, v in PROMPTS.items()}
    sides = SIZES if groups else [512]
    meta = dict(revision=Path(source).name, groups=groups, device=str(mx.default_device()),
                python=platform.python_version(), system=platform.platform(),
                packages={p: version(p) for p in ("mlx", "mlx-vlm", "transformers", "Pillow")},
                weights_gib=hw.size(model)/2**30, prompts=PROMPTS)
    (out / f"{mode}.json").write_text(json.dumps(meta, indent=2))

    def predict(kind, im, side):
        # Камера предполагается источником декодированного RGB. Resize входит в замер.
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        frame = resize(im, side)
        result = generate(model, processor, prompts[kind], [frame],
                          max_tokens=8, temperature=0.0, verbose=False)
        mx.synchronize()
        duration = time.perf_counter() - start
        return getattr(result, "text", str(result)).strip().upper(), duration, mx.get_peak_memory()/2**30

    for side in sides:
        for kind in PROMPTS:
            path = next(p for k, p, _ in samples if k == kind)
            predict(kind, read(path), side)
    with (out / f"{mode}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("kind frame side label answer seconds peak_gib".split())
        for i, (kind, path, label) in enumerate(samples):
            im = read(path)
            # Циклически меняем порядок разрешений, чтобы нагрев не пришёлся на один размер.
            j = i % len(sides)
            for side in sides[j:] + sides[:j]:
                answer, duration, peak = predict(kind, im, side)
                writer.writerow([kind, i, side, label, answer, duration, peak])
                f.flush()
                print(mode, i+1, side, label, answer, round(duration, 3), flush=True)


def summarize(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary = []
    for mode in ("base", "ptq"):
        meta = json.loads((out / f"{mode}.json").read_text())
        with (out / f"{mode}.csv").open() as f:
            data = list(csv.DictReader(f))
        for side in ([512] if mode == "base" else SIZES):
            for kind, n in [("real", 29), ("synthetic", 48)]:
                rows = [r for r in data if r["kind"] == kind and int(r["side"]) == side]
                if len(rows) != n or len({r["frame"] for r in rows}) != n:
                    raise ValueError("Неполная серия")
                t = sorted(float(r["seconds"]) for r in rows)
                summary.append(dict(mode=mode, side=side, kind=kind,
                                    **metrics([(r["label"], r["answer"]) for r in rows]),
                                    p50=st.median(t), p95=t[math.ceil(.95*n)-1],
                                    fps=n/sum(t), peak_gib=max(float(r["peak_gib"]) for r in rows),
                                    weights_gib=meta["weights_gib"]))
    save(out / "summary.csv", summary)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (key, title, limit) in zip(axes.flat, [
            ("accuracy", "Доля верных ответов", .95), ("macro_f1", "Macro F1", None),
            ("p95", "p95, с", 1), ("peak_gib", "Пик MLX, GiB", 8)]):
        for kind in PROMPTS:
            rows = [r for r in summary if r["kind"] == kind]
            ax.plot(range(6), [r[key] for r in rows], "o-", label=kind)
        if limit:
            ax.axhline(limit, color="gray", linestyle="--")
        ax.set_xticks(range(6), ["8b/512"] + [f"4b/{s}" for s in SIZES])
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.savefig(out / "metrics.png", dpi=160)
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="all", choices=["all", "base", "ptq", "control", "summary"])
    parser.add_argument("--photos", type=Path, default=ROOT / "data/real")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "all":
        for variant in ["base", "ptq"]:
            subprocess.run([sys.executable, "-u", __file__, variant, "--photos", str(args.photos),
                            "--out", str(args.out)], check=True)
        summarize(args.out)
    elif args.mode == "summary":
        summarize(args.out)
    elif args.mode == "control":
        control(prepare(args.photos), args.out)
    else:
        measure(prepare(args.photos), args.out, args.mode)
