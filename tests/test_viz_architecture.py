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
        m = outs[L]["mask"]
        for cls in ("sev", "mod", "nd"):
            img = outs[L][cls]
            assert img.shape == (129, 135)
            assert (img[m] >= 0).all() and (img[m] <= 1).all()
            assert np.isnan(img[~m]).all()


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def test_draw_slab_returns_artist():
    fig, ax = plt.subplots()
    img = np.random.rand(20, 21)
    art = va.draw_slab(ax, img, x0=0.0, y0=0.0, w=1.0, h=1.0,
                       skew=0.35, cmap="Reds", vmin=0, vmax=1)
    assert art is not None
    plt.close(fig)


def test_draw_slab_border_matches_yshear_geometry():
    # The border polygon must trace the y-shear parallelogram (right edge up
    # by skew*w), not an x-shear one — guards the Task-4 border bug.
    fig, ax = plt.subplots()
    img = np.random.rand(10, 12)
    x0, y0, w, h, skew = 1.0, 2.0, 1.5, 1.0, 0.4
    va.draw_slab(ax, img, x0=x0, y0=y0, w=w, h=h, skew=skew,
                 cmap="Reds", vmin=0, vmax=1)
    assert len(ax.lines) == 1
    xd, yd = ax.lines[0].get_xdata(), ax.lines[0].get_ydata()
    # closed polygon: 4 corners + repeated first
    expected_x = [x0, x0 + w, x0 + w, x0, x0]
    expected_y = [y0, y0 + skew * w, y0 + h + skew * w, y0 + h, y0]
    assert np.allclose(xd, expected_x)
    assert np.allclose(yd, expected_y)
    plt.close(fig)


@pytest.mark.skipif(not (os.path.exists(PREP) and os.path.exists(PRED1)),
                    reason="data npz absent")
def test_main_writes_png_and_pdf(tmp_path):
    base = str(tmp_path / "arch_fig")
    va.main(["--out", base, "--no_telegram"])
    assert os.path.exists(base + ".png")
    assert os.path.exists(base + ".pdf")
    assert os.path.getsize(base + ".png") > 50_000  # non-trivial render
