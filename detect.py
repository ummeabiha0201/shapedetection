
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO(
    "runs/detect/shape_detection_new-2/weights/best.pt"
)


# ---------------- COLOUR DETECTION ----------------

def detect_colour(roi):

    if roi.size == 0:
        return "Unknown"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    colours = {
        "Red": [
            ([0, 70, 50], [10, 255, 255]),
            ([170, 70, 50], [179, 255, 255])
        ],
        "Orange": [([11, 70, 50], [24, 255, 255])],
        "Yellow": [([25, 70, 50], [35, 255, 255])],
        "Green": [([36, 70, 50], [85, 255, 255])],
        "Blue": [([86, 70, 50], [130, 255, 255])],
        "Purple": [([131, 70, 50], [169, 255, 255])],
        "White": [([0, 0, 200], [179, 50, 255])],
        "Black": [([0, 0, 0], [179, 255, 50])],
        "Grey": [([0, 0, 51], [179, 69, 199])]
    }

    max_pixels = 0
    detected_colour = "Unknown"

    for colour, ranges in colours.items():

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper in ranges:

            current_mask = cv2.inRange(
                hsv, np.array(lower), np.array(upper)
            )

            mask = cv2.bitwise_or(mask, current_mask)

        pixels = cv2.countNonZero(mask)

        if pixels > max_pixels:
            max_pixels = pixels
            detected_colour = colour

    return detected_colour


# ---------------- CONTOUR DETECTION ----------------

def detect_rectangles(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    kernel = np.ones((3, 3), np.uint8)

    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detections = []

    for contour in contours:

        area = cv2.contourArea(contour)

        # Ignore very small and excessively large contours
        if area < 2000 or area > frame.shape[0] * frame.shape[1] * 0.85:
            continue

        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(
            contour, 0.02 * perimeter, True
        )

        # Check for four corners
        if len(approx) != 4:
            continue

        if not cv2.isContourConvex(approx):
            continue

        # Check whether corners are approximately 90 degrees
        points = approx.reshape(4, 2).astype(float)

        valid_angles = True

        for i in range(4):

            a = points[(i - 1) % 4] - points[i]
            b = points[(i + 1) % 4] - points[i]

            denominator = np.linalg.norm(a) * np.linalg.norm(b)

            if denominator == 0:
                valid_angles = False
                break

            cosine = np.dot(a, b) / denominator

            if abs(cosine) > 0.3:
                valid_angles = False
                break

        if not valid_angles:
            continue

        # Find rotated bounding rectangle
        rect = cv2.minAreaRect(contour)

        width, height = rect[1]

        if min(width, height) == 0:
            continue

        ratio = max(width, height) / min(width, height)

        if ratio <= 1.15:
            shape = "Square"
        else:
            shape = "Rectangle"

        x, y, w, h = cv2.boundingRect(contour)

        detections.append(
            (x, y, x + w, y + h, shape)
        )

    return detections


# ---------------- OVERLAP CHECK ----------------

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])

    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


# ---------------- DISPLAY FUNCTION ----------------

def draw_detection(frame, output, box, shape, source):

    x1, y1, x2, y2 = box

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    w = x2 - x1
    h = y2 - y1

    roi = frame[
        y1 + h // 4 : y2 - h // 4,
        x1 + w // 4 : x2 - w // 4
    ]

    colour = detect_colour(roi)

    label = f"{shape} | {colour} | {source}"

    # Green for YOLO, blue for OpenCV-assisted detection
    box_colour = (0, 255, 0)

    if "CV" in source:
        box_colour = (255, 150, 0)

    cv2.rectangle(
        output, (x1, y1), (x2, y2),
        box_colour, 2
    )

    cv2.circle(
        output, (cx, cy), 5,
        (0, 0, 255), -1
    )

    cv2.putText(
        output, label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, box_colour, 2
    )

    cv2.putText(
        output, f"({cx}, {cy})",
        (cx + 10, cy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (0, 0, 255), 2
    )


# ---------------- WEBCAM ----------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    output = frame.copy()

    # YOLO detections
    results = model(
        frame,
        conf=0.2,
        imgsz=640,
        verbose=False
    )

    # Independent OpenCV detections
    contour_detections = detect_rectangles(frame)

    used_contours = set()

    for box in results[0].boxes:

        coordinates = tuple(
            map(int, box.xyxy[0].tolist())
        )

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        shape = model.names[class_id]

        source = f"YOLO {confidence:.2f}"

        # Find the best matching OpenCV rectangle
        best_index = -1
        best_overlap = 0.5

        for i, contour_box in enumerate(contour_detections):

            if i in used_contours:
                continue

            overlap = calculate_iou(
                coordinates, contour_box[:4]
            )

            if overlap > best_overlap:
                best_overlap = overlap
                best_index = i

        # Correct YOLO prediction using contour geometry
        if best_index != -1:

            shape = contour_detections[best_index][4]

            used_contours.add(best_index)

            source = "YOLO+CV"

        draw_detection(
            frame, output, coordinates, shape, source
        )

    # Display rectangles that YOLO completely missed
    for i, contour_box in enumerate(contour_detections):

        if i not in used_contours:

            draw_detection(
                frame,
                output,
                contour_box[:4],
                contour_box[4],
                "CV"
            )

    cv2.imshow("Hybrid Shape Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
