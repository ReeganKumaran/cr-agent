"""Device-free checks of calibration geometry and elixir reading on synthetic frames."""
import numpy as np, cv2
from live.calibrate import Calibration
from live.perception import read_elixir

CAL = Calibration({"arena_corners": [[40, 200], [1040, 200], [1040, 1800], [40, 1800]],
                   "hand_slots": [[300, 2050], [500, 2050], [700, 2050], [900, 2050]],
                   "elixir_bar": [[260, 2250], [1000, 2250]], "image_size": [1080, 2400], "device_size": [1080, 2400]})


def test_tile_pixel_roundtrip():
    for x, y in [(0, 0), (9, 16), (17.5, 31.5), (3.5, 25.5)]:
        px = CAL.tile_to_px(x, y)
        assert np.allclose(CAL.px_to_tile(*px), (x, y), atol=1e-6)
    assert np.allclose(CAL.tile_center_px(0, 0), (40 + 1000 / 36, 200 + 1600 / 64))


def test_elixir_reading():
    for true in [0, 2.5, 5, 7.3, 10]:
        img = np.full((2400, 1080, 3), 40, np.uint8)
        x1 = int(260 + (1000 - 260) * true / 10)
        if true > 0:
            cv2.rectangle(img, (260, 2240), (x1, 2260), (200, 40, 200), -1)  # BGR magenta-purple
        assert abs(read_elixir(img, CAL) - true) <= 0.2, (true, read_elixir(img, CAL))


def test_scaled_calibration():
    s = CAL.scaled_to(540, 1200)
    assert np.allclose(s.tile_to_px(9, 16), np.array(CAL.tile_to_px(9, 16)) / 2)
