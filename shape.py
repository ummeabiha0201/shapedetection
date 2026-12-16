
import cv2
import numpy as np


def classify_shape(contour):

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area <= 0 or perimeter <= 0:
        return "Unknown"

    approx = cv2.approxPolyDP(
        contour, 0.02 * perimeter, True
    )

    vertices = len(approx)

    if vertices == 3:
        return "Triangle"

    # Rotated bounding rectangle
    rect = cv2.minAreaRect(contour)
    w, h = rect[1]

    if min(w, h) <= 0:
        return "Unknown"

    aspect = max(w, h) / min(w, h)

    # Rotated extent
    extent = area / (w * h)

    # Coarser polygon approximation
    coarse = cv2.approxPolyDP(
        contour, 0.05 * perimeter, True
    )

    # Detect ordinary and rounded rectangles
    if len(coarse) == 4 and extent > 0.82:

        if cv2.isContourConvex(coarse):

            if aspect <= 1.12:
                return "Square"

            return "Rectangle"

    # Circularity
    circularity = (
        4 * np.pi * area / perimeter**2
    )

    if vertices >= 5 and len(contour) >= 5:

        try:

            _, (a, b), _ = cv2.fitEllipse(contour)

            ellipse_area = np.pi * a * b / 4

            if ellipse_area > 0:

                fit = area / ellipse_area

                if 0.88 <= fit <= 1.12:

                    if circularity > 0.80 and aspect <= 1.15:
                        return "Circle"

                    if circularity > 0.50:
                        return "Ellipse"

        except cv2.error:
            pass

    if vertices >= 5:
        return "Polygon"

    return "Unknown"
