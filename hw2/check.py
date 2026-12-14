"""Проверка алгоритма на одном слое без загрузки Qwen."""
import csv
from collections import Counter

import mlx.core as mx
import mlx.nn as nn

from experiment import ROOT, compress, scenes, size

mx.random.seed(42)
layer = nn.QuantizedLinear(4096, 1024, bits=8, group_size=64)
x = mx.random.normal((32, 4096))
before = size(layer)
y = layer(x)
mx.eval(y)
compress(layer)
z = layer(x)
error = (mx.linalg.norm(z-y) / mx.linalg.norm(y)).item()
assert z.shape == y.shape and 0 < error < 1 and size(layer) < before
assert Counter(label for _, label in scenes()) == dict.fromkeys(["LEFT", "CENTER", "RIGHT", "NONE"], 12)
with (ROOT / "layer.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["device", "before_bytes", "after_bytes", "relative_l2"])
    writer.writerow([str(mx.default_device()), before, size(layer), error])
