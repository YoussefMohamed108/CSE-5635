import numpy as np
import pytest

from projects.panorama_stitcher.core import VARIANTS, run


@pytest.mark.parametrize("variant", VARIANTS)
def test_run_returns_result_or_is_pending(variant):
    images = [np.zeros((240, 320, 3), np.uint8) for _ in range(2)]
    try:
        result = run(images, {"variant": variant})
    except NotImplementedError:
        pytest.skip("panorama_stitcher not implemented yet")
    assert result.images, "run() should return at least one output image"
