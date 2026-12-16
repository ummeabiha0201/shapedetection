
import cv2
import numpy as np


def extract_contour(frame, box):

    x1, y1, x2, y2 = box

    # Add space around the YOLO bounding box
    padding = 15

    left = max(0, x1 - padding)
    top = max(0, y1 - padding)

    right = min(frame.shape[1], x2 + padding)
    bottom = min(frame.shape[0], y2 + padding)

    roi = frame[top:bottom, left:right].copy()

    if roi.size == 0:
        return None

    h, w = roi.shape[:2]

    if h < 10 or w < 10:
        return None

    mask = np.zeros((h, w), np.uint8)

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    # Object location relative to the cropped image
    rx = max(1, x1 - left)
    ry = max(1, y1 - top)

    rw = min(x2 - left, w - 1) - rx
    rh = min(y2 - top, h - 1) - ry

    if rw <= 0 or rh <= 0:
        return None

    rectangle = (rx, ry, rw, rh)

    try:

        cv2.grabCut(
            roi,
            mask,
            rectangle,
            bg_model,
            fg_model,
            2,
            cv2.GC_INIT_WITH_RECT
        )

    except cv2.error:
        return None

    # Convert GrabCut output to binary mask
    binary = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)

    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    # Reject very small extracted contours
    if cv2.contourArea(contour) < 0.15 * rw * rh:
        return None

    # Convert ROI coordinates to full-frame coordinates
    contour = contour + np.array(
        [[[left, top]]], dtype=np.int32
    )

    return contour
