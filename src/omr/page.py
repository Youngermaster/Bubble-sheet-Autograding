"""Page detection and perspective rectification.

Finds the sheet inside the photo/scan and flattens it to a top-down view. When
no convincing page outline exists — which is the case for tightly cropped
digital renders — the whole frame is used unchanged. Either way the result is
resampled into the canonical frame so downstream stages always see the same
geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .imaging import CANONICAL_LONG_SIDE, resize_long_side, to_gray

# A candidate outline must cover at least this share of the frame to be trusted
# as the page; anything smaller is a header bar, a table or a logo.
MIN_PAGE_AREA_RATIO = 0.25


@dataclass
class RectifiedPage:
    """A page flattened into the canonical frame."""

    bgr: np.ndarray
    quad: np.ndarray | None
    detected: bool

    @property
    def gray(self) -> np.ndarray:
        return to_gray(self.bgr)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the canonical frame."""
        height, width = self.bgr.shape[:2]
        return width, height


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    points = points.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    ordered[0] = points[np.argmin(total)]  # top-left has the smallest x+y
    ordered[2] = points[np.argmax(total)]  # bottom-right the largest
    ordered[1] = points[np.argmin(diff)]  # top-right has the smallest y-x
    ordered[3] = points[np.argmax(diff)]
    return ordered


def find_page_quad(gray: np.ndarray) -> np.ndarray | None:
    """Return the four corners of the page, or None if no plausible one exists."""
    height, width = gray.shape[:2]
    frame_area = float(height * width)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 180)
    # Close small gaps so a dashed or anti-aliased border still forms one contour.
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(contour) < MIN_PAGE_AREA_RATIO * frame_area:
            break  # contours are sorted, so everything after this is smaller too
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx)
    return None


def four_point_transform(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp the quadrilateral to a rectangle, keeping its largest edge lengths."""
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    width, height = max(width, 1), max(height, 1)

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, destination)
    return cv2.warpPerspective(image, matrix, (width, height))


def rectify(image: np.ndarray, long_side: int = CANONICAL_LONG_SIDE) -> RectifiedPage:
    """Flatten the page in `image` and resample it into the canonical frame."""
    gray = to_gray(image)
    quad = find_page_quad(gray)
    flattened = four_point_transform(image, quad) if quad is not None else image
    return RectifiedPage(
        bgr=resize_long_side(flattened, long_side),
        quad=quad,
        detected=quad is not None,
    )
