"""cvkit: small shared helpers used by every project in this portfolio.

The course guide asks for "a shared utils module"; this is it. Keep it tiny and
dependency-light (NumPy + OpenCV only) so any project can import it.
"""

from .io import decode_image, encode_png_data_url, load_image, resize_max_side
from .result import CVResult

__all__ = [
    "CVResult",
    "decode_image",
    "encode_png_data_url",
    "load_image",
    "resize_max_side",
]
