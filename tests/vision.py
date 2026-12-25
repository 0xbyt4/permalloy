"""The vision tower against transformers' own on the same weights (tests/model.sh runs it).

    python -I tests/vision.py <permalloy binary> <mmproj.gguf>      with torch, transformers (qwen4_exp) and pillow 13 or later

Pictures made here go through `permalloy tower` and through `Qwen4ExpVisionModel` holding the mmproj's tensors (as
`permalloy weights` decodes them), fed by the release's image processor within permalloy's pixel bounds. Every row of every
picture must point the way the reference's does: a cosine of 0.99 at least. They cover a picture taken as it is,
one enlarged, one shrunk, one under the least size, and two that their files say to turn.

Pillow's resize goes down before across for some sizes since 13.0, as permalloy's does (the 1700 x 1100 picture); an older
one makes other pixels of them. The last picture is resized down first as it lies, across first once turned.
"""

import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
import PIL
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

if int(PIL.__version__.split(".")[0]) < 13:
    sys.exit(f"pillow 13 or later is needed: {PIL.__version__} resizes some pictures to other pixels")
binary, mmproj = sys.argv[1:3]
MIN_PIXELS, MAX_PIXELS = 256 * 256, 1536 * 1536

meta = subprocess.run([binary, "dump", mmproj], capture_output=True, text=True, check=True).stdout
shapes = {name: [int(d) for d in dims.split(", ")] for name, dims in re.findall(r"^(\S+) \[([\d, ]+)\] ", meta, re.M)}
server = subprocess.Popen([binary, "weights", mmproj], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def key(name):
    return int(re.search(rf"^clip\.vision\.{re.escape(name)} = (\d+)$", meta, re.M).group(1))


def tensor(name):
    """A tensor in torch's order: ggml's dims reversed."""
    dims = shapes[name]
    server.stdin.write(f"{name} 0 {int(np.prod(dims[1:]))}\n".encode())
    server.stdin.flush()
    rows, k = struct.unpack("<II", server.stdout.read(8))
    return torch.from_numpy(np.frombuffer(server.stdout.read(4 * rows * k), dtype=np.float32).reshape(dims[::-1]).copy())


config = Qwen4ExpVisionConfig(
    depth=key("block_count"), hidden_size=key("embedding_length"), intermediate_size=key("feed_forward_length"),
    num_heads=key("attention.head_count"), patch_size=key("patch_size"), spatial_merge_size=key("spatial_merge_size"),
    out_hidden_size=key("projection_dim"), num_position_embeddings=shapes["v.position_embd.weight"][1],
)
config._attn_implementation = "eager"
tower = Qwen4ExpVisionModel(config).float().eval()
names = [("attn.proj.", "attn_out."), ("attn.qkv.", "attn_qkv."), ("mlp.linear_fc1.", "ffn_up."), ("mlp.linear_fc2.", "ffn_down."), ("norm1.", "ln1."), ("norm2.", "ln2.")]
state = {}
for name in tower.state_dict():
    if name == "patch_embed.proj.weight":  # the convolution's two frames
        state[name] = torch.stack([tensor("v.patch_embd.weight"), tensor("v.patch_embd.weight.1")], dim=2)
    elif name.startswith("blocks."):
        _, layer, rest = name.split(".", 2)
        old, new = next(pair for pair in names if rest.startswith(pair[0]))
        state[name] = tensor(f"v.blk.{layer}.{rest.replace(old, new, 1)}")
    else:
        state[name] = tensor({"patch_embed.proj.bias": "v.patch_embd.bias", "pos_embed.weight": "v.position_embd.weight"}.get(name) or name.replace("merger.linear_fc1.", "mm.0.").replace("merger.linear_fc2.", "mm.2.").replace("merger.norm.", "v.post_ln."))
tower.load_state_dict(state)
processor = Qwen2VLImageProcessorPil(min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, patch_size=config.patch_size, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3)


def picture(w, h, seed):
    """Shapes and a number over noise of every grain: what a resize must get right."""
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h))
    for grain in (1, 4, 16):
        noise = Image.fromarray(rng.integers(0, 256, (h // grain + 1, w // grain + 1, 3), dtype=np.uint8)).resize((w, h), Image.NEAREST)
        im = Image.blend(im, noise, 0.5)
    d = ImageDraw.Draw(im)
    d.ellipse((w * 0.08, h * 0.12, w * 0.42, h * 0.12 + w * 0.34), fill=(220, 30, 30))
    d.rectangle((w * 0.58, h * 0.15, w * 0.9, h * 0.15 + w * 0.32), fill=(30, 60, 220))
    d.text((w * 0.3, h * 0.7), "4718", fill="white", font=ImageFont.load_default(size=max(10, int(h * 0.2))))
    return im


failures = 0
with tempfile.TemporaryDirectory() as tmp:
    for i, (w, h) in enumerate([(640, 480), (500, 375), (1700, 1100), (90, 61), (1000, 600), (1000, 740)]):
        exif = Image.Exif()
        exif[0x0112] = 6 if i >= 4 else 1  # 6: a camera held upright, its picture stored on its side
        picture(w, h, i).save(f"{tmp}/{i}.png", exif=exif)
        im = ImageOps.exif_transpose(Image.open(f"{tmp}/{i}.png")).convert("RGB")
        subprocess.run([binary, "tower", mmproj, f"{tmp}/{i}.png", f"{tmp}/{i}.rows", str(config.out_hidden_size)], check=True, capture_output=True)
        raw = open(f"{tmp}/{i}.rows", "rb").read()
        grid = struct.unpack("<II", raw[:8])
        mine = np.frombuffer(raw[8:], dtype=np.float32).reshape(-1, config.out_hidden_size).astype(np.float64)
        inputs = processor(images=im, return_tensors="pt")
        with torch.no_grad():
            theirs = tower(inputs["pixel_values"].float(), grid_thw=inputs["image_grid_thw"]).pooler_output
        theirs = (theirs[0] if isinstance(theirs, (list, tuple)) else theirs).numpy().astype(np.float64)
        want = tuple(int(x) // 2 for x in inputs["image_grid_thw"][0][1:])
        if grid != want or mine.shape != theirs.shape:
            ok, detail = False, f"a grid of {grid}, the reference's is {want}"
        else:
            cos = (mine * theirs).sum(1) / (np.linalg.norm(mine, axis=1) * np.linalg.norm(theirs, axis=1) + 1e-12)
            ok, detail = bool(np.isfinite(mine).all() and cos.min() >= 0.99), f"cosine to the reference's rows: least {cos.min():.5f}, mean {cos.mean():.5f}"
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} the tower's rows of a {w} x {h} picture ({grid[0]} x {grid[1]} tokens): {detail}", flush=True)
sys.exit(failures != 0)
