"""Запуск из корня проекта: HF_HUB_OFFLINE=1 python -u hw2/experiment.py"""
import csv
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODEL = "mlx-community/Qwen3-VL-8B-Instruct-8bit"
PROMPT = ("Which third of the image contains the blue circle? "
          "Reply only LEFT, CENTER, RIGHT, or NONE if absent.")
LABELS = ["LEFT", "CENTER", "RIGHT", "NONE"]


def scenes():
    # Каждый класс встречается 12 раз. Номер файла не подсказывает ответ.
    rng = random.Random(42)
    folder = ROOT / "frames"
    folder.mkdir(exist_ok=True)
    labels = LABELS * 12
    rng.shuffle(labels)
    for i, label in enumerate(labels):
        im = Image.new("RGB", (512, 384), "#edece5")
        draw = ImageDraw.Draw(im)
        distractors = ["blue", "orange", "green"]
        rng.shuffle(distractors)
        for j, color in enumerate(distractors):
            x = 85 + 171 * j + rng.randint(-24, 24)
            y = rng.randint(65, 319)
            r = rng.choice([18, 30, 45])
            box = (x-r, y-r, x+r, y+r)
            if label == LABELS[j]:
                draw.ellipse(box, fill="blue")
            elif color == "blue":
                draw.rectangle(box, fill=color)
            else:
                draw.ellipse(box, fill=color)
        path = folder / f"{i:02}.png"
        im.save(path)
        yield path, label


def size(model):
    from mlx.utils import tree_flatten
    return sum(a.nbytes for _, a in tree_flatten(model.parameters()))


def compress(model):
    import mlx.core as mx
    import mlx.nn as nn

    changed = {}
    for name, layer in model.named_modules():
        # Оставляем embedding, нормы и неквантованные слои как есть.
        if not isinstance(layer, nn.QuantizedLinear) or layer.bits != 8:
            continue
        if layer.mode != "affine":
            continue
        # Восстанавливаем по одной матрице, чтобы не держать полную BF16-копию.
        group = layer.group_size
        w = mx.dequantize(layer.weight, layer.scales, layer.biases,
                          group_size=group, bits=8, mode="affine")
        packed, scales, offsets = mx.quantize(w, group_size=group, bits=4, mode="affine")
        mx.eval(packed, scales, offsets)
        # biases здесь — смещения групп. Обычный bias линейного слоя сохраняется.
        layer.weight, layer.scales, layer.biases = packed, scales, offsets
        layer.bits = 4
        changed[name] = group
        del w
    if not changed:
        raise RuntimeError("В модели нет подходящих 8-битных слоёв")
    mx.clear_cache()
    return changed


def cached_model():
    from huggingface_hub import hf_hub_download

    # Путь в snapshots сохраняет ревизию. resolve() привёл бы к отдельному blob.
    config = hf_hub_download(MODEL, "config.json", local_files_only=True)
    return Path(config).parent


def measure(mode):
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    OUT.mkdir(exist_ok=True)
    data = list(scenes())
    source = str(cached_model())
    model, processor = load(source)
    mx.eval(model.parameters())
    initial = size(model)
    changed = compress(model) if mode == "ptq" else {}
    if changed and size(model) >= initial:
        raise RuntimeError("Размер параметров не уменьшился")
    prompt = apply_chat_template(processor, load_config(source), PROMPT, num_images=1)
    meta = dict(model=MODEL, revision=Path(source).name, device=str(mx.default_device()),
                system=platform.platform(), python=platform.python_version(),
                packages={p: version(p) for p in ("mlx", "mlx-vlm", "transformers", "Pillow")},
                before_bytes=initial, weight_bytes=size(model), groups=changed,
                prompt=PROMPT, temperature=0, max_tokens=8)
    (OUT / f"{mode}.json").write_text(json.dumps(meta, indent=2))
    with (OUT / f"{mode}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "sha256", "label", "answer", "seconds", "peak_gib"])
        # Первый кадр повторяется для прогрева и один раз входит в измерения.
        for i, (path, label) in enumerate([data[0]] + data):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            mx.synchronize()
            mx.reset_peak_memory()
            start = time.perf_counter()
            result = generate(model, processor, prompt, [str(path)],
                              max_tokens=8, temperature=0.0, verbose=False)
            mx.synchronize()
            elapsed = time.perf_counter() - start
            answer = getattr(result, "text", str(result)).strip().upper()
            peak = mx.get_peak_memory() / 2**30
            print(mode, i, label, answer, round(elapsed, 3), flush=True)
            if i:
                writer.writerow([path.name, digest, label, answer, elapsed, peak])
                f.flush()


def summarize():
    rows, reference = [], None
    for mode in ("base", "ptq"):
        meta = json.loads((OUT / f"{mode}.json").read_text())
        with (OUT / f"{mode}.csv").open() as f:
            data = list(csv.DictReader(f))
        keys = [(r["frame"], r["sha256"], r["label"]) for r in data]
        check = (keys, {k: v for k, v in meta.items() if k not in ("groups", "weight_bytes")})
        if len(set(keys)) != 48 or len(data) != 48 or (reference and reference != check):
            raise ValueError("Разные условия или неполная серия")
        reference = check
        t = sorted(float(r["seconds"]) for r in data)
        rows.append([mode, 100 * statistics.mean(r["answer"] == r["label"] for r in data),
                     statistics.median(t), t[math.ceil(.95 * len(t))-1],
                     len(t)/sum(t), max(float(r["peak_gib"]) for r in data),
                     meta["weight_bytes"]/2**30])
    header = ["mode", "accuracy_pct", "p50_s", "p95_s", "requests_s", "peak_gib", "weights_gib"]
    with (OUT / "summary.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    a, b = rows
    table = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        table.append("| " + row[0] + " | " + " | ".join(f"{v:.3f}" for v in row[1:]) + " |")
    table += ["", f"После PTQ медиана изменилась на {(b[2]/a[2]-1)*100:+.1f}%, "
              f"пик MLX на {(b[5]/a[5]-1)*100:+.1f}%, размер весов на {(b[6]/a[6]-1)*100:+.1f}%, "
              f"точность на {b[1]-a[1]:+.2f} п.п.",
              "", "Цель p95 ≤ 1 с " + ("достигнута." if b[3] <= 1 else "не достигнута."),
              "На этих кадрах " + ("есть выигрыш по медиане." if b[2] < a[2] else "ускорения по медиане нет."),
              "Для проверки на роботе нужны реальные сцены и длительная серия."]
    report = "\n".join(table)
    (OUT / "comparison.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Процессы завершаются между сериями, освобождая модель и кэш MLX.
        for variant in ("base", "ptq"):
            subprocess.run([sys.executable, "-u", __file__, variant], check=True)
        summarize()
    elif sys.argv[1:] == ["summary"]:
        summarize()
    elif sys.argv[1:] in (["base"], ["ptq"]):
        measure(sys.argv[1])
    else:
        sys.exit("Допустимые режимы: base, ptq, summary")
