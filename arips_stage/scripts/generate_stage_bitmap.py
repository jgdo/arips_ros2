#!/usr/bin/env python3
"""Regenerate the Stage world bitmap from an occupancy-grid map.

Stage (libstage) treats image pixels darker than 127 as occupied walls and
everything brighter as free space, so an occupancy-grid PGM can be used almost
directly. This script makes the thresholding explicit and writes a pure
black/white PNG that the world file in `worlds/` references.

Usage:
    python3 scripts/generate_stage_bitmap.py \
        <colcon_ws>/src/arips_maps/maps/map_tuning.pgm \
        <colcon_ws>/src/arips_ros2/arips_stage/worlds/map_tuning_stage.png
"""

import sys

from PIL import Image


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f'usage: {sys.argv[0]} <map.pgm> <output.png>')
    source, target = sys.argv[1], sys.argv[2]

    image = Image.open(source)
    if image.mode != 'L':
        sys.exit(f'{source}: expected an 8-bit grayscale map, got mode {image.mode}')

    # Stage's pixel threshold is 127 (see Stg::polys_from_image_file); unknown
    # (205) therefore counts as free space, which keeps unmapped areas drivable.
    bitmap = image.point(lambda value: 0 if value <= 127 else 255, mode='L')
    bitmap.save(target)
    print(f'wrote {target} ({bitmap.size[0]}x{bitmap.size[1]} px)')


if __name__ == '__main__':
    main()
