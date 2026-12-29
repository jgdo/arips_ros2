#!/usr/bin/env python3
"""Convert an occupancy-grid PGM to a black-and-white Stage floorplan."""

import sys

from PIL import Image


def generate_stage_bitmap(source, target) -> tuple[int, int]:
    """Write a Stage floorplan PNG and return its dimensions."""
    with Image.open(source) as image:
        if image.mode != 'L':
            raise ValueError(f'{source}: expected an 8-bit grayscale map, got mode {image.mode}')

        # Stage's pixel threshold is 127, so unknown (205) counts as free space.
        with image.point(lambda value: 0 if value <= 127 else 255, mode='L') as bitmap:
            # Stage scales the black pixels, not the image, to the model size. Without
            # black pixels at the borders, all walls would be displaced.
            bitmap.putpixel((0, 0), 0)
            bitmap.putpixel((bitmap.width - 1, bitmap.height - 1), 0)
            bitmap.save(target, format='PNG')
            return bitmap.size


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f'usage: {sys.argv[0]} <map.pgm> <output.png>')
    source, target = sys.argv[1], sys.argv[2]
    try:
        width, height = generate_stage_bitmap(source, target)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    print(f'wrote {target} ({width}x{height} px)')


if __name__ == '__main__':
    main()
