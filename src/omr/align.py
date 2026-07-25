"""Registering a sheet onto the template's canonical frame.

A template only means something if a student's sheet can be put into exactly the
same frame. Page rectification already removes most of the difference — the two
provided v3 sheets are 616x990 and 665x1057 yet rectify to within three pixels
of each other — but a photo taken by hand also needs residual rotation, scale
and perspective removed.

Three methods are tried in order and the first that passes its sanity check
wins: feature homography, ECC refinement, then plain rectification.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import enhance_for_features, to_gray
from .models import Alignment
from .page import RectifiedPage, rectify


@dataclass
class AlignConfig:
    max_features: int = 5000
    ratio_test: float = 0.75
    ransac_threshold: float = 4.0
    min_inliers: int = 25
    max_corner_shift: float = 0.25  # share of the frame diagonal a corner may move
    min_area_ratio: float = 0.5  # warped frame may not shrink/grow beyond these
    max_area_ratio: float = 2.0
    ecc_working_width: int = 600
    ecc_iterations: int = 200


@dataclass
class Registration:
    """An input image placed into the template's canonical frame."""

    bgr: np.ndarray
    alignment: Alignment

    @property
    def gray(self) -> np.ndarray:
        return to_gray(self.bgr)


def _is_plausible(matrix: np.ndarray, size: tuple[int, int], config: AlignConfig) -> bool:
    """Reject homographies that fold, mirror or wildly distort the page."""
    width, height = size
    corners = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
    ).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)

    if not np.all(np.isfinite(warped)):
        return False
    diagonal = float(np.hypot(width, height))
    if np.max(np.linalg.norm(warped - corners.reshape(-1, 2), axis=1)) > (
        config.max_corner_shift * diagonal
    ):
        return False

    area = abs(cv2.contourArea(warped.astype(np.float32)))
    reference_area = float(width * height)
    if not config.min_area_ratio <= area / reference_area <= config.max_area_ratio:
        return False
    return bool(cv2.isContourConvex(warped.astype(np.float32)))


def _homography(
    moving: np.ndarray, fixed: np.ndarray, config: AlignConfig
) -> tuple[np.ndarray | None, int, int]:
    """Feature-based homography mapping `moving` onto `fixed`."""
    orb = cv2.ORB_create(nfeatures=config.max_features)
    kp_moving, des_moving = orb.detectAndCompute(enhance_for_features(moving), None)
    kp_fixed, des_fixed = orb.detectAndCompute(enhance_for_features(fixed), None)
    if des_moving is None or des_fixed is None or len(kp_moving) < 4 or len(kp_fixed) < 4:
        return None, 0, 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [
        m
        for pair in matcher.knnMatch(des_moving, des_fixed, k=2)
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < config.ratio_test * n.distance
    ]
    if len(good) < config.min_inliers:
        return None, 0, len(good)

    src = np.float32([kp_moving[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_fixed[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, config.ransac_threshold)
    inliers = int(mask.sum()) if mask is not None else 0
    if matrix is None or inliers < config.min_inliers:
        return None, inliers, len(good)
    return matrix, inliers, len(good)


def _ecc(
    moving: np.ndarray, fixed: np.ndarray, config: AlignConfig
) -> np.ndarray | None:
    """Intensity-based euclidean refinement, used when features are too sparse.

    It is run on a downscaled pair for speed and then rescaled: ECC only has to
    recover a small residual rotation/translation, which survives downsampling.
    """
    scale = config.ecc_working_width / max(fixed.shape[1], 1)
    if scale >= 1.0:
        scale = 1.0
    small = (int(fixed.shape[1] * scale), int(fixed.shape[0] * scale))
    moving_small = cv2.resize(moving, small).astype(np.float32) / 255.0
    fixed_small = cv2.resize(fixed, small).astype(np.float32) / 255.0

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        config.ecc_iterations,
        1e-6,
    )
    try:
        _, warp = cv2.findTransformECC(
            fixed_small, moving_small, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 5
        )
    except cv2.error:
        return None

    # Undo the downscale: S @ W @ S^-1 expressed for a 2x3 affine matrix.
    warp[0, 2] /= scale
    warp[1, 2] /= scale
    return np.vstack([warp, [0, 0, 1]]).astype(np.float32)


def register(
    image: np.ndarray,
    reference_gray: np.ndarray,
    config: AlignConfig | None = None,
) -> Registration:
    """Rectify `image` and map it onto the frame of `reference_gray`."""
    config = config or AlignConfig()
    height, width = reference_gray.shape[:2]
    size = (width, height)

    page: RectifiedPage = rectify(image, long_side=max(size))
    moving = page.bgr
    if page.size != size:
        moving = cv2.resize(moving, size, interpolation=cv2.INTER_CUBIC)
    moving_gray = to_gray(moving)

    matrix, inliers, matches = _homography(moving_gray, reference_gray, config)
    if matrix is not None and _is_plausible(matrix, size, config):
        return Registration(
            bgr=cv2.warpPerspective(moving, matrix, size, flags=cv2.INTER_CUBIC),
            alignment=Alignment(
                method="homography",
                inliers=inliers,
                matches=matches,
                page_detected=page.detected,
            ),
        )

    affine = _ecc(moving_gray, reference_gray, config)
    if affine is not None and _is_plausible(affine, size, config):
        return Registration(
            bgr=cv2.warpPerspective(moving, affine, size, flags=cv2.INTER_CUBIC),
            alignment=Alignment(
                method="ecc", inliers=inliers, matches=matches, page_detected=page.detected
            ),
        )

    return Registration(
        bgr=moving,
        alignment=Alignment(
            method="rectify-only", inliers=inliers, matches=matches, page_detected=page.detected
        ),
    )
