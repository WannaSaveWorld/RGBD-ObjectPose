import numpy as np
import pytest

from objectpose.mixed_training import encode_instances, paste_instance, read_selection


def test_copy_paste_subtracts_foreground_from_previous_label():
    canvas = np.zeros((5, 5, 3), dtype=np.uint8)
    old = np.zeros((5, 5), dtype=bool)
    old[0:4, 0:4] = True
    sprites = [(0, old.copy())]
    foreground = np.full((3, 3, 3), 177, dtype=np.uint8)
    opaque = np.eye(3, dtype=bool)
    paste_instance(canvas, sprites, foreground, opaque, 1, x=1, y=1)
    assert len(sprites) == 2
    assert np.count_nonzero(sprites[0][1]) == 13
    assert np.count_nonzero(sprites[1][1]) == 3
    assert not (sprites[0][1] & sprites[1][1]).any()
    assert (canvas[sprites[1][1]] == 177).all()
    assert not canvas[~sprites[1][1]].any()


@pytest.mark.parametrize("selection", [
    '{"2": {"train": [[1, 0]], "val": [[2, 0]]}}',
    '{"1": {"train": [[3, 0]], "val": [[3, 1]]}}',
])
def test_source_scene_exclusion_and_frame_disjointness(tmp_path, selection):
    manifest = tmp_path / "selection.json"
    manifest.write_text(selection)
    with pytest.raises(ValueError):
        read_selection(manifest)


@pytest.mark.parametrize("slice_width", [24, 48])
def test_fix_rejects_unrepresentable_occlusion_polygons(slice_width):
    solid = np.zeros((64, 64), dtype=bool)
    solid[8:56, 8:56] = True
    hole = solid.copy()
    left = (64 - slice_width) // 2
    hole[20:44, left:left + slice_width] = False
    assert encode_instances([(0, solid)], min_iou=0.90)
    assert encode_instances([(0, hole)], min_iou=0.90) is None
