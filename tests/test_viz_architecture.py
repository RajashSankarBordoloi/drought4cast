import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import viz_architecture as va


def test_parse_input_range_endash():
    start, end = va.parse_input_range("Feb 2018 – Jul 2018")
    assert start == 201802
    assert end == 201807


def test_parse_input_range_hyphen_fallback():
    # tolerate a plain hyphen too
    start, end = va.parse_input_range("Jan 2016 - Jun 2016")
    assert start == 201601
    assert end == 201606


def test_yyyymm_index():
    times = np.array([201805, 201806, 201807, 201808], dtype=np.int32)
    assert va.yyyymm_index(times, 201807) == 2
    with pytest.raises(ValueError):
        va.yyyymm_index(times, 209901)


def test_reconstruct_map_places_pixels_and_nans_land():
    mask = np.array([[True, False], [False, True]], dtype=bool)  # 2 land px
    vec = np.array([5.0, 9.0], dtype=np.float32)
    out = va.reconstruct_map(vec, mask)
    assert out.shape == (2, 2)
    assert out[0, 0] == 5.0 and out[1, 1] == 9.0
    assert np.isnan(out[0, 1]) and np.isnan(out[1, 0])
