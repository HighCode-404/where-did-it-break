"""Make synthetic 'handwritten' test images (macOS handwriting font). Real photos are the real test."""
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf"
SAMPLES = {
    "student1_sign_error.jpg": ["Q: x² - 5x + 6 = 0", "x² - 2x - 3x + 6 = 0", "(x - 2)(x - 3) = 0", "x = -2 or x = -3"],
    "student2_divided_by_x.jpg": ["Q: x² = 7x", "x = 7"],
}

for name, lines in SAMPLES.items():
    img = Image.new("RGB", (900, 120 + 100 * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((60, 60 + 100 * i), line, font=ImageFont.truetype(FONT, 52), fill=(20, 30, 90))
    img.save(f"samples/{name}")
