
#!/usr/bin/env python3

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("--output", default="image.mem")
args = parser.parse_args()

# Load 28x28 grayscale image
im = Image.open(args.image).convert("L")

if im.size != (28, 28):
    raise ValueError("Expected a 28x28 MNIST image")

# Match ModelSim quantization exactly
img_u8 = np.array(im, dtype=np.float32)

img_q = np.rint((img_u8 / 255.0) * 127.0).astype(np.int8)

# Flatten row-major
flat = img_q.flatten()

# Write signed int8 values as hexadecimal
with Path(args.output).open("w") as f:
    for value in flat:
        f.write(f"{int(value) & 0xff:02x}\n")

print("Generated image.mem")
print("Pixel count:", len(flat))
print("Minimum:", flat.min())
print("Maximum:", flat.max())
print("First 10 values:", flat[:10].tolist())

