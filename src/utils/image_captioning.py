"""Stamp wrapped text inside a normalized YOLO box on a copy of an RGB image."""

from PIL import Image, ImageDraw, ImageFont

from utils.roi import YoloBox, yolo_roi_to_xyxy

DEFAULT_CAPTION_REGION = '0.5 0.85 0.96 0.26'


def stamp_caption(image: Image.Image, text: str, region: YoloBox, *, opacity: float = 1.0) -> Image.Image:
    result = image.convert('RGB')
    if not text.strip():
        return result
    x, y, right, bottom = yolo_roi_to_xyxy(region, *result.size, even_dims=False)
    panel = result.crop((x, y, right, bottom))
    original = panel.copy() if opacity < 1 else None
    draw = ImageDraw.Draw(panel)
    pad = min(5, panel.width // 10, panel.height // 10)
    width = panel.width - 2 * pad
    for size in range(min(24, max(10, image.height // 22)), 9, -1):
        font = ImageFont.load_default(size=size)
        lines, line = [], ''
        for word in text.split():
            proposed = f'{line} {word}'.strip()
            if line and font.getlength(proposed) > width:
                lines.append(line)
                line = ''
            for char in ((' ' if line else '') + word):
                if line and font.getlength(line + char) > width:
                    lines.append(line)
                    line = ''
                line += char
        lines.append(line)
        step = sum(font.getmetrics()) + 1
        capacity = max(1, (panel.height - 2 * pad) // step)
        if len(lines) <= capacity:
            break
    if len(lines) > capacity:
        lines = lines[:capacity]
        while lines[-1] and font.getlength(lines[-1] + '…') > width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += '…'
    top = max(pad, panel.height - pad - len(lines) * step)
    for i, line in enumerate(lines):
        draw.text((panel.width // 2, top + i * step), line, fill='white', font=font,
                  anchor='mt', stroke_width=1, stroke_fill='#202020')
    if original is not None:
        panel = Image.blend(original, panel, opacity)
    result.paste(panel, (x, y))
    return result
