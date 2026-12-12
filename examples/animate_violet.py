"""Render the six-group demonstration for the Violet example."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont


def render(args):
    W, H = (1100, 760)
    C = (550, 393)
    scale = 682 / 1024
    # Label, layer tags, focal point, display center and scale.
    groups = [
        ('前髪と髪飾り', ('front hair', 'headwear'), (302, 96), (192, 144), 1.0),
        ('顔と表情', ('ears', 'face', 'eyebrow', 'eyewhite', 'irides', 'eyelash', 'mouth', 'nose'), (304, 100), (192, 377), 1.21),
        ('後ろ髪', ('back hair',), (278, 446), (192, 604), 0.211),
        ('上着と袖', ('topwear', 'neck', 'neckwear', 'handwear'), (318, 305), (908, 144), 0.536),
        ('スカートと装飾', ('bottomwear', 'objects'), (272, 597), (908, 377), 0.349),
        ('脚とブーツ', ('legwear', 'footwear'), (324, 733), (908, 604), 0.333),
    ]
    with ZipFile(args.archive) as z:
        manifest = json.loads(z.read('layers.json'))

        def read(name):
            return Image.open(BytesIO(z.read(name))).convert('RGBA')
        source = read('src_img.png')
        layers = [(l['tag'], read('layers/' + l['file'])) for l in manifest['layers'] if l['visible']]
    if source.size != (576, 1024) or sorted((name for name, _ in layers)) != sorted((name for g in groups for name in g[1])):
        raise ValueError('This layout requires the 19 visible layers from examples/violet.png.')

    # Compose each group in the order recorded by the CLI.
    sprites = []
    for _, names, *_ in groups:
        group = Image.new('RGBA', source.size)
        for tag, layer in layers:
            if tag in names:
                group.alpha_composite(layer)
        box = group.getchannel('A').getbbox()
        sprites.append((group.crop(box), box))

    def font(name, size):
        path = Path('/System/Library/Fonts') / name
        return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)

    title = font('Avenir Next.ttc', 26)
    mono = font('SFNSMono.ttf', 14)
    jp_path = args.font or next(Path('/System/Library/Fonts').glob('*角*W5.ttc'), None)
    if jp_path:
        jp = ImageFont.truetype(str(jp_path), 17)
    else:
        jp = ImageFont.load_default(size=17)
        labels = ['Bangs & accessories', 'Face & expression', 'Back hair', 'Top & sleeves', 'Skirt & details', 'Legs & boots']
        groups = [(label, *group[1:]) for label, group in zip(labels, groups)]

    # Draw the fixed backdrop once.
    bg = Image.new('RGB', (W, H), '#131323')
    d = ImageDraw.Draw(bg)
    for i in range(50, 0, -1):
        k = 1 - i / 50
        col = (19 + round(26 * k), 19 + round(23 * k), 35 + round(44 * k))
        x, y = C
        d.ellipse((x - 205 - i * 8, y - 240 - i * 8, x + 205 + i * 8, y + 240 + i * 8), fill=col)
    for i in range(15, W, 27):
        for j in range(68, H, 27):
            r, g, b = bg.getpixel((i, j))
            d.point((i, j), fill=(r + 19, g + 19, b + 26))
    for r in (239, 244):
        d.ellipse((550 - r, 394 - r, 550 + r, 394 + r), outline='#403e60')
    for i in range(3):
        y = 37 - i * 6
        d.polygon([(28, y), (43, y - 7), (58, y), (43, y + 7)], ['#6353aa', '#9789ff', '#d7ceff'][i])
    d.text((69, 31), 'i-See-through', anchor='lm', font=title, fill='#f3edff')
    d.text((1064, 31), '1 IMAGE   /   19 LAYERS', anchor='rm', font=mono, fill='#d7ccff')
    for x, y, r in ((348, 165, 6), (780, 196, 5), (306, 587, 4), (765, 584, 6), (743, 106, 3), (423, 691, 3)):
        d.polygon([(x - r, y), (x - 1, y - 1), (x, y - r * 1.6), (x + 1, y - 1), (x + r, y), (x + 1, y + 1), (x, y + r * 1.6), (x - 1, y + 1)], fill='#c6baff')
    source = source.resize((round(576 * scale), round(1024 * scale)), Image.Resampling.LANCZOS)

    def ease(x):
        x = max(0, min(1, x))
        return x * x * x * (10 + x * (-15 + x * 6))

    def drawframe(t):
        frame = bg.copy()
        d = ImageDraw.Draw(frame)
        for i, (name, tags, focus, (dx, dy), s) in enumerate(groups):
            u = ease((t - i % 3 * 0.072 - i // 3 * 0.038) / 0.818)
            v = ease((u - 0.7) / 0.3)
            if v:
                side = 1 if i < 3 else -1
                x0 = dx + side * 124
                x1 = dx + side * 195
                y0 = dy
                xc = x1 + (x0 - x1) * v
                color = tuple((round(aa + (bb - aa) * v) for aa, bb in zip(frame.getpixel((x0, y0)), (165, 151, 224))))
                d.line((xc, y0, x1, y0), fill=color, width=1)
                d.ellipse((xc - 3, y0 - 3, xc + 3, y0 + 3), fill=color)
                label_y = dy + 112
                tw = d.textlength(name, font=jp)
                color = tuple((round(aa + (bb - aa) * v) for aa, bb in zip(frame.getpixel((dx, label_y)), (235, 230, 255))))
                d.text((dx + 13, label_y + round(5 * (1 - v))), name, anchor='mm', font=jp, fill=color)
                d.text((dx - tw / 2 - 8, label_y + round(5 * (1 - v))), f'{i % 3 * 2 + i // 3 + 1:02d}', anchor='mm', font=mono, fill=tuple((round(a * 0.78) for a in color)))
            if u < 0.001:
                continue
            art, (l, top, r, b) = sprites[i]
            fx, fy = focus
            x0 = C[0] + (fx - 288) * scale
            y0 = C[1] + (fy - 512) * scale
            x = x0 + (dx - x0) * u
            y = y0 + (dy - y0) * u + (i % 3 - 1) * 72 * u * (1 - u)
            sc = scale + (s - scale) * u
            size = (round(art.width * sc), round(art.height * sc))
            pic = art.resize(size, Image.Resampling.LANCZOS)
            if u < 0.24:
                pic.putalpha(pic.getchannel('A').point(lambda a: a * ease(u / 0.24)))
            frame.paste(pic, (round(x + (l - fx) * sc), round(y + (top - fy) * sc)), pic)
        frame.paste(source, (C[0] - source.width // 2, C[1] - source.height // 2), source)
        return frame

    def small(i):
        return drawframe(i / 40).resize((880, 608), Image.Resampling.LANCZOS)

    # Share one palette across the loop to prevent color flicker.
    palette = Image.new('RGB', (880, 1216))
    palette.paste(small(40))
    palette.paste(small(22), (0, 608))
    palette = palette.quantize(256, method=Image.Quantize.MEDIANCUT)
    frames = [small(i).quantize(palette=palette, dither=Image.Dither.NONE) for i in range(41)]
    frames[0].save(args.output, save_all=True, append_images=frames[1:] + frames[-2:0:-1], duration=[900] + [50] * 39 + [2350] + [50] * 39, disposal=1, loop=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, help="Japanese font for labels. Uses English if unavailable.")
    render(parser.parse_args())
