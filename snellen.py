import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import fftconvolve

# (decimal acuity, letters in the row, Snellen label)
ROWS = [
    (0.1, "P", "20/200"),
    (0.2, "NE", "20/100"),
    (0.3, "CFL", "20/70"),
    (0.4, "DPCL", "20/50"),
    (0.5, "YZNRF", "20/40"),
    (0.6, "FPCOPF", "20/32"),
    (0.7, "URYZTOP", "20/28"),
    (0.8, "ZNDEFLO", "20/25"),
    (0.9, "PCORFLZ", "20/22"),
    (1.0, "UYFETPLR", "20/20"),
    (1.5, "LYZEFTLPD", "20/13"),
    (2.0, "ONULRYZTN", "20/10"),
]

STROKE_PX = 9   # extra thickening of the letters (in pixels at font size 300)

def render_letter(char, height_px):
    """Letter as a float array (1 = ink, 0 = background), height_px tall."""
    font = ImageFont.load_default(size=300)
    canvas = Image.new("L", (500, 500), 0)
    ImageDraw.Draw(canvas).text((100, 50), char, fill=255, font=font,
                                stroke_width=STROKE_PX, stroke_fill=255)

    letter = canvas.crop(canvas.getbbox())   # cut to the letter's bounding box
    scale = height_px / letter.height
    new_size = (max(1, round(letter.width * scale)), height_px)
    letter = letter.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(letter, dtype=float) / 255


def make_snellen_chart(pixel_arcmin, margin_px=200):
    """Snellen chart image: 1 = white paper, 0 = black ink.

    Returns the image and a list of (decimal acuity, Snellen label,
    y position of the row centre in pixels) for every row.
    """
    rows = []
    for acuity, letters, _ in ROWS:
        # a letter of the 1.0 row is 5 arcmin tall; lower acuity = larger letter
        height_px = round(5 / acuity / pixel_arcmin)
        glyphs = [render_letter(ch, height_px) for ch in letters]
        gap = height_px   # space between letters, roughly one letter width

        width = sum(g.shape[1] for g in glyphs) + gap * (len(glyphs) - 1)
        row = np.zeros((height_px, width))
        x = 0
        for g in glyphs:
            row[:, x:x + g.shape[1]] = g
            x += g.shape[1] + gap
        rows.append(row)

    # Centre every row horizontally, leave blank space below it,
    # and remember where each row ended up vertically
    chart_width = max(r.shape[1] for r in rows)
    pieces = []
    labels = []
    y = margin_px   # the chart starts below the top margin
    for row, (acuity, _, snellen) in zip(rows, ROWS):
        h, w = row.shape
        padded = np.zeros((h, chart_width))
        left = (chart_width - w) // 2
        padded[:, left:left + w] = row
        pieces.append(padded)
        pieces.append(np.zeros((h // 2, chart_width)))
        labels.append((acuity, snellen, y + h / 2))
        y += h + h // 2

    ink = np.vstack(pieces)
    ink = np.pad(ink, margin_px)   # white margin around the chart
    return 1 - ink, labels

def blur_image(image, psf, half_width=128):
    """Convolve an image with the central part of a PSF."""
    c = psf.shape[0] // 2
    kernel = psf[c - half_width:c + half_width + 1,
                 c - half_width:c + half_width + 1]
    kernel = kernel / kernel.sum()   # renormalize after cropping
    return fftconvolve(image, kernel, mode="same")