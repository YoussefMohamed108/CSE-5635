import numpy as np
import pytest

from projects.leaf_disease_classifier.core import VARIANTS, run


@pytest.mark.parametrize("variant", VARIANTS)
def test_run_returns_result_or_is_pending(variant):
    images = [np.zeros((240, 320, 3), np.uint8) for _ in range(1)]
    try:
        result = run(images, {"variant": variant})
    except NotImplementedError:
        pytest.skip("leaf_disease_classifier not implemented yet")
    assert result.images, "run() should return at least one output image"
