"""Animate the visible Iris layers directly from the CLI archive."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont, ImageOps

WIDTH, HEIGHT = 960, 500
MID = WIDTH // 2, 260
# Label, parts, destination, display height, vertical focus in canvas coordinates.
GROUPS = [
    ("Hair & face", ("back hair", "ears", "face"), (765, 143), 222, 0.40),
    ("Clothing", ("legwear", "topwear", "neck", "neckwear", "handwear", "objects"),
     (194, 359), 254, 0.72),
    ("Facial features", ("nose", "mouth", "eyewhite", "irides", "eyelash", "eyebrow"),
     (765, 358), 385, 0.38),
    ("Front hair", ("front hair",), (194, 144), 299, 0.27),
]


def ease(t):
    t = max(0, min(1, t))
    return t * t * t * (10 + t * (-15 + 6 * t))


def mix(a, b, t):
    return round(a + (b - a) * t)


def load(path):
    with ZipFile(path) as archive:
        info = json.loads(archive.read("layers.json"))
        source = Image.open(BytesIO(archive.read(info["source"]))).convert("RGBA")
        layers = []
        for layer in info["layers"]:
            if layer["visible"]:
                art = Image.open(BytesIO(archive.read("layers/" + layer["file"]))).convert("RGBA")
                index = next(i for i, group in enumerate(GROUPS) if layer["tag"] in group[1])
                layers.append((art, index))
    return source, layers


def render(archive, output, font_path=None):
    def font(size):
        return ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default(size=size)

    source, layers = load(archive)
    source = ImageOps.contain(source, (330, 420), Image.Resampling.LANCZOS)
    base = Image.new("RGB", (WIDTH, HEIGHT), "#eef0fc")
    draw = ImageDraw.Draw(base)
    for x in range(0, WIDTH, 22):
        for y in range(48, HEIGHT, 22):
            draw.point((x, y), fill="#c5cbe3")
    for i, color in enumerate(("#a4a1fc", "#8278f6", "#594bd9")):
        y = 30 - i * 5
        draw.polygon([(24, y), (37, y - 6), (50, y), (37, y + 6)], color)
    draw.text((60, 26), "i-See-through", font=font(22), anchor="lm", fill="#30294e")
    draw.text((930, 26), f"1 illustration    /    {len(layers)} visible layers", font=font(16),
              anchor="rm", fill="#5c567b")
    guides = base.copy()
    draw = ImageDraw.Draw(guides)
    for label, _, (x, y), _, _ in GROUPS:
        side = 1 if x < MID[0] else -1
        draw.line((x + 89 * side, y, x + 142 * side, y), fill="#978bd5", width=2)
        draw.ellipse((x + 89 * side - 3, y - 3, x + 89 * side + 3, y + 3), "#7966ec")
        draw.text((x, y + 97), label, font=font(17), anchor="mm", fill="#443f68")

    def place(frame, art, x, y):
        frame.paste(art, (round(x - art.width / 2), round(y - art.height / 2)), art)

    def frame_at(t):
        progress = [ease((t - i * .055) / .835) for i in range(len(GROUPS))]
        frame = Image.blend(base, guides, ease((t - .56) / .44))
        # The original remains visible as a reference when the predictions fan out.
        place(frame, source, *MID)
        if t <= 0:
            return frame
        parts = Image.new("RGBA", frame.size)
        for art, index in layers:
            _, _, (x, y), height, focus = GROUPS[index]
            u = progress[index]
            h = mix(source.height, height, u)
            w = round(art.width * h / art.height)
            cx = mix(MID[0], x, u)
            cy = mix(MID[1], y + height * (.5 - focus), u)
            cy -= round((1 if y < MID[1] else -1) * 42 * u * (1 - u))
            resized = art.resize((w, h), Image.Resampling.LANCZOS)
            parts.alpha_composite(resized, dest=(cx - w // 2, cy - h // 2))
        predicted = frame.copy()
        predicted.paste(parts, (0, 0), parts)
        return Image.blend(frame, predicted, ease(t / .14))

    frames = [frame_at(i / 33) for i in range(34)]
    palette = Image.new("RGB", (WIDTH, HEIGHT * 3))
    for i, n in enumerate((0, 17, 33)):
        palette.paste(frames[n], (0, HEIGHT * i))
    palette = palette.quantize(256, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(output, save_all=True, append_images=frames[1:] + frames[-2:0:-1],
                   loop=0, duration=[1100] + [40] * 32 + [2100] + [40] * 32, disposal=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", help="optional TrueType font")
    args = parser.parse_args()
    render(args.archive, args.output, args.font)
