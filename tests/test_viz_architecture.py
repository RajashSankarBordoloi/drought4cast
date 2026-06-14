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


PREP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data/processed/preprocessed_data_seq_len_6.npz")

@pytest.mark.skipif(not os.path.exists(PREP), reason="preprocessed npz absent")
def test_get_input_slabs_real():
    slabs, meta = va.get_input_slabs(
        PREP, end_yyyymm=201807,
        channels=["SMP", "rainfall", "ndvi", "VPD", "MaxTemp", "enso"])
    # spatial channels are real 129x135 maps, finite over land, NaN off-land
    for name in ["SMP", "rainfall", "ndvi", "VPD", "MaxTemp"]:
        img = slabs[name]
        assert img.shape == (129, 135)
        assert np.isfinite(img[meta["mask"]]).all()
        assert np.isnan(img[~meta["mask"]]).all()
    # enso is spatially constant -> scalar value carried in meta, not a map
    assert "enso" in meta["scalars"]
    assert np.isfinite(meta["scalars"]["enso"])
    assert meta["front_label"] == "Jul 2018"


def test_parse_input_range_rejects_garbage():
    with pytest.raises(ValueError):
        va.parse_input_range("not a range")


PRED1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "predictions_mamba_dual_lead1.npz")

@pytest.mark.skipif(not os.path.exists(PRED1), reason="prediction npz absent")
def test_get_output_slabs_real():
    outs = va.get_output_slabs("Feb 2018 – Jul 2018")
    assert set(outs.keys()) == {1, 2, 3}
    assert outs[1]["target"] == "Aug 2018"
    assert outs[2]["target"] == "Sep 2018"
    assert outs[3]["target"] == "Oct 2018"
    for L in (1, 2, 3):
        for cls in ("sev", "mod", "nd"):
            img = outs[L][cls]
            assert img.shape == (129, 135)
        # P(SEV) is a probability over land
        m = outs[L]["mask"]
        assert (outs[L]["sev"][m] >= 0).all() and (outs[L]["sev"][m] <= 1).all()
