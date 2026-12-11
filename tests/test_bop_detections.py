import numpy as np
import pytest

from objectpose.bop_detections import decode_uncompressed_rle


def test_bop_masks_are_decoded_in_column_major_order():
    mask = decode_uncompressed_rle({"size": [2, 3], "counts": [1, 2, 1, 1, 1]})
    np.testing.assert_array_equal(mask, [[False, True, True], [True, False, False]])


def test_bop_rle_rejects_wrong_image_length():
    with pytest.raises(ValueError, match="RLE"):
        decode_uncompressed_rle({"size": [2, 3], "counts": [1, 3]})
