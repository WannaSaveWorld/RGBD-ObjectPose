from pathlib import Path

import numpy as np
import pytest

from objectpose.reference_masks import check_bank_encoder, class_scores, masked_crop, reference_entries


def test_masked_crop_keeps_aspect_ratio_and_zeros_unmasked_pixels():
    bgr = np.full((8, 10, 3), [30, 20, 10], np.uint8)
    mask = np.zeros(bgr.shape[:2], bool)
    mask[2:4, 2:8] = True
    mask[2, 4] = False
    crop = masked_crop(bgr, mask, size=6)
    assert crop.shape == (6, 6, 3)
    assert crop[2, 0].tolist() == [10, 20, 30]
    assert not crop[2, 2].any()
    assert not crop[[0, 1, 4, 5]].any()


def test_class_scores_average_best_five_within_each_class():
    bank = np.array([[1], [1], [1], [1], [0], [-1], [0.6], [0.6]])
    ids, scores = class_scores(np.array([[1]]), bank, np.array([5] * 6 + [8] * 2))
    assert ids.tolist() == [5, 8]
    np.testing.assert_allclose(scores, [[0.8, 0.6]])


def test_reference_entries_select_train():
    split = {"5": {"train": [[6, 0]], "val": [[7, 0]]}}
    assert list(reference_entries(Path("reference"), split)) == [
        (5, Path("reference/test/000005"), 6, 0),
    ]



def test_reference_bank_rejects_a_different_encoder():
    bank = {"encoder": {"weights_sha256": "original"}}
    check_bank_encoder(bank, {"weights_sha256": "original"})
    with pytest.raises(ValueError, match="encoder"):
        check_bank_encoder(bank, {"weights_sha256": "changed"})
