"""Create a compact public contact sheet from the selected local keyframes."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from run import HERE, STATE

PAIRS = [
    ("Reveal", "01-human-reveal", "02-hamster-reveal"),
    ("House key", "03-human-key", "04-hamster-key"),
    ("Open door", "05-human-door", "06-hamster-door"),
    ("Gold gifts", "07-human-gold", "08-hamster-gold"),
    ("Celebration", "09-human-celebration", "10-hamster-celebration"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="utrecht-birthday-02")
    args = parser.parse_args()
    root = STATE / args.run_id / "assets"
    tile = 256
    label_height = 54
    sheet = Image.new("RGB", (5 * tile, 2 * (tile + label_height)), "#f3f1e9")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for column, (moment, human_id, hamster_id) in enumerate(PAIRS):
        for row, ident in enumerate((human_id, hamster_id)):
            path = root / ident / "image.png"
            if not path.is_file():
                raise FileNotFoundError(path)
            with Image.open(path) as image:
                thumbnail = ImageOps.fit(image.convert("RGB"), (tile, tile))
            x, y = column * tile, row * (tile + label_height)
            sheet.paste(thumbnail, (x, y))
            draw.text((x + 8, y + tile + 6), moment, fill="#182025", font=font)
            draw.text((x + 8, y + tile + 27), "Human" if row == 0 else "Hamster",
                      fill="#4c5b62", font=font)
    out = HERE / "samples" / "keyframes-contact-sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
