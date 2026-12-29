from PIL import Image

from arips_stage.stage_bitmap import generate_stage_bitmap


def test_black_pixels_span_the_image(tmp_path):
    """Stage would otherwise stretch the walls."""
    image = Image.new('L', (8, 6), 254)
    image.putpixel((4, 3), 0)
    image.putpixel((5, 3), 205)  # unknown
    image.save(tmp_path / 'map.pgm')
    assert generate_stage_bitmap(tmp_path / 'map.pgm', tmp_path / 'map.png') == (8, 6)
    bitmap = Image.open(tmp_path / 'map.png')
    black = [(x, y) for y in range(6) for x in range(8) if bitmap.getpixel((x, y)) == 0]
    assert black == [(0, 0), (4, 3), (7, 5)]
