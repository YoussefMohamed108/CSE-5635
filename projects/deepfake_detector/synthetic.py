"""Synthetic stand-ins for real and manipulated faces.

The real deepfake datasets need a licence check (see README "Data"), so the FFT baseline is
first fit on images generated here. They copy the two frequency-domain fingerprints that the
literature reports for fakes, without any real person's face:

* camera images have a smooth ~1/f power spectrum plus sensor noise at the highest frequencies;
* GAN / auto-encoder output is up-sampled from a coarse grid (zero insertion + small kernel),
  which leaves periodic bumps in the high-frequency tail, and face-swap pipelines blend a
  smoothed face into the frame, which removes the high frequencies inside the face.

Everything is seeded so the shipped weights in models/fft_logreg.json are reproducible.
"""

from __future__ import annotations

import cv2
import numpy as np


def pink_noise(size: int, rng: np.random.Generator, alpha: float | None = None) -> np.ndarray:
    """Grayscale image in [0, 255] whose power spectrum falls off as 1/f^alpha (like natural photos)."""
    alpha = rng.uniform(1.6, 2.4) if alpha is None else alpha
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spectrum = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) / f ** (alpha / 2)
    img = np.real(np.fft.ifft2(spectrum))
    img = (img - img.min()) / (img.max() - img.min() + 1e-9)
    return (img * 255).astype(np.float32)


def _jpeg(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 96))])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def upconv(img: np.ndarray, factor: int) -> np.ndarray:
    """Imitate a transposed-convolution up-sampler: shrink, insert zeros, smooth with a short kernel.

    The short kernel cannot fully remove the spectral copies that zero insertion creates, so
    the result keeps the "checkerboard" bumps a generator leaves behind.
    """
    small = cv2.resize(img, (img.shape[1] // factor, img.shape[0] // factor), interpolation=cv2.INTER_AREA)
    up = np.zeros(img.shape, np.float32)
    up[::factor, ::factor] = small
    # triangle kernel of length 2*factor-1 = bilinear interpolation; its sinc^2 response only
    # damps (does not remove) the spectral copies at multiples of 1/factor
    k = np.concatenate([np.arange(1, factor + 1), np.arange(factor - 1, 0, -1)]).astype(np.float32) / factor
    return cv2.sepFilter2D(up, -1, k, k)


def face_frame(fake: bool, seed: int = 1, size: tuple[int, int] = (480, 640)) -> np.ndarray:
    """A cartoon 'video frame' with one skin-coloured face.

    ``fake=False``: the whole frame gets camera noise and JPEG, like a real recording.
    ``fake=True``:  the face region is replaced by a generator-like version of itself (up-sampled
    from 1/2 or 1/4 resolution, or smoothed) and blended in with a soft seam, the way face-swap
    tools paste a synthesised face into an untouched frame.
    """
    rng = np.random.default_rng(seed)
    h, w = size
    side = max(h, w)
    bg = pink_noise(side, rng)[:h, :w]
    frame = cv2.merge([bg * 0.5 + 60, bg * 0.5 + 70, bg * 0.4 + 60])

    # face geometry and skin tone, jittered per seed
    centre = (int(w / 2 + rng.uniform(-0.1, 0.1) * w), int(h / 2 + rng.uniform(-0.08, 0.08) * h))
    axes = (int(w * rng.uniform(0.13, 0.2)), int(h * rng.uniform(0.25, 0.33)))
    skin = np.array([120, 150, 205], np.float32) + rng.uniform(-15, 15, 3)  # BGR, inside the YCrCb skin range
    texture = pink_noise(side, rng)[:h, :w] - 128
    face = np.empty_like(frame)
    face[:] = skin
    face += texture[..., None] * rng.uniform(0.25, 0.45)
    for dx in (-1, 1):  # eyes and mouth give the crop some real edges
        cv2.ellipse(face, (centre[0] + dx * axes[0] // 2, centre[1] - axes[1] // 4), (axes[0] // 5, axes[1] // 9), 0, 0, 360, (60, 50, 50), -1)
    cv2.ellipse(face, (centre[0], centre[1] + axes[1] // 2), (axes[0] // 2, axes[1] // 10), 0, 0, 360, (80, 80, 150), -1)
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, centre, axes, 0, 0, 360, 1.0, -1)

    if fake:
        if rng.random() < 0.6:
            factor = int(rng.choice([2, 4]))
            face = np.dstack([upconv(face[..., c], factor) for c in range(3)])
        else:
            face = cv2.GaussianBlur(face, (0, 0), rng.uniform(1.2, 2.5))
        mask = cv2.GaussianBlur(mask, (0, 0), 6)  # soft blending seam
        # the untouched background keeps its camera noise; the pasted face does not have any
        frame = frame + rng.normal(0, rng.uniform(2, 6), frame.shape)
        frame = frame * (1 - mask[..., None]) + face * mask[..., None]
    else:
        frame = frame * (1 - mask[..., None]) + face * mask[..., None]
        frame = frame + rng.normal(0, rng.uniform(2, 6), frame.shape)
    return _jpeg(frame, rng)


def dataset(n_per_class: int, seed: int = 0, size: tuple[int, int] = (360, 480)) -> tuple[list[np.ndarray], np.ndarray]:
    """``n_per_class`` real and fake frames (smaller than the demo frames to keep fitting fast)."""
    base = seed * 100_000
    images = [face_frame(False, base + i, size) for i in range(n_per_class)]
    images += [face_frame(True, base + 50_000 + i, size) for i in range(n_per_class)]
    labels = np.array([0] * n_per_class + [1] * n_per_class, np.float32)
    return images, labels
