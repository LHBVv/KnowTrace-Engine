"""Render the reviewed geometric KnowTrace B mark with the existing Pillow dependency."""

from pathlib import Path

from PIL import Image, ImageDraw


def render_icon(size):
    scale = size * 4 / 64
    image = Image.new("RGBA", (size * 4, size * 4))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (0, 0, 64 * scale - 1, 64 * scale - 1), radius=15 * scale, fill="#1F5B4C"
    )
    draw.ellipse(
        (14 * scale, 40 * scale, 24 * scale, 50 * scale),
        outline="white",
        width=max(1, round(4 * scale)),
    )
    points = []
    for step in range(101):
        t = step / 100
        x = (1 - t) ** 3 * 23 + 3 * (1 - t) ** 2 * t * 33 + 3 * (1 - t) * t * t * 29 + t**3 * 39
        y = (1 - t) ** 3 * 41 + 3 * (1 - t) ** 2 * t * 37 + 3 * (1 - t) * t * t * 25 + t**3 * 22
        points.append((x * scale, y * scale))
    draw.line(points, fill="white", width=max(1, round(4 * scale)))
    for x, y in (points[0], points[-1]):
        r = 2 * scale
        draw.ellipse((x - r, y - r, x + r, y + r), fill="white")
    draw.ellipse((38 * scale, 13 * scale, 52 * scale, 27 * scale), fill="#F2B233")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def main():
    destination = Path(__file__).resolve().parents[1] / "src/kb_agent/web/knowtrace.ico"
    sizes = [16, 24, 32, 48, 64, 256]
    images = [render_icon(size) for size in sizes]
    images[-1].save(destination, sizes=[(size, size) for size in sizes], append_images=images[:-1])
    print("brand_icon_sizes", len(sizes))


if __name__ == "__main__":
    main()
