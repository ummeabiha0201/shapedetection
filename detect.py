
import cv2
import numpy as np
from ultralytics import YOLO
from shape import classify_shape
from segmentation import extract_contour


# ---------------- LOAD MODEL ----------------

model = YOLO(
    "runs/detect/shape_detection_new-2/weights/best.pt"
)


# ---------------- COLOUR DETECTION ----------------

def detect_colour(roi, object_mask=None):

    if roi.size == 0:
        return "Unknown"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    colours = {
        "Red": [
            ([0, 70, 50], [10, 255, 255]),
            ([170, 70, 50], [179, 255, 255])
        ],
        "Orange": [
            ([11, 70, 50], [24, 255, 255])
        ],
        "Yellow": [
            ([25, 70, 50], [35, 255, 255])
        ],
        "Green": [
            ([36, 70, 50], [85, 255, 255])
        ],
        "Blue": [
            ([86, 70, 50], [130, 255, 255])
        ],
        "Purple": [
            ([131, 70, 50], [169, 255, 255])
        ],
        "White": [
            ([0, 0, 200], [179, 69, 255])
        ],
        "Black": [
            ([0, 0, 0], [179, 255, 49])
        ],
        "Grey": [
            ([0, 0, 50], [179, 69, 199])
        ]
    }

    max_pixels = 0
    detected_colour = "Unknown"

    for colour, ranges in colours.items():

        mask = np.zeros(
            hsv.shape[:2], dtype=np.uint8
        )

        for lower, upper in ranges:

            current_mask = cv2.inRange(
                hsv,
                np.array(lower),
                np.array(upper)
            )

            mask = cv2.bitwise_or(
                mask, current_mask
            )

        # Ignore pixels outside the object's contour
        if object_mask is not None:

            mask = cv2.bitwise_and(
                mask, object_mask
            )

        pixels = cv2.countNonZero(mask)

        if pixels > max_pixels:

            max_pixels = pixels
            detected_colour = colour

    return detected_colour


# ---------------- DISPLAY FUNCTION ----------------

def draw_detection(
    frame, output, box, shape, source, contour=None
):

    x1, y1, x2, y2 = box

    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return

    # Default centre using bounding box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    w = x2 - x1
    h = y2 - y1

    # Default colour detection using central ROI
    roi = frame[
        y1 + h // 4 : y2 - h // 4,
        x1 + w // 4 : x2 - w // 4
    ]

    colour = detect_colour(roi)

    # Use contour if GrabCut succeeds
    if contour is not None:

        # -------- CENTROID CALCULATION --------

        M = cv2.moments(contour)

        if M["m00"] != 0:

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

        # -------- CONTOUR-BASED COLOUR --------

        object_mask = np.zeros(
            frame.shape[:2], dtype=np.uint8
        )

        cv2.drawContours(
            object_mask,
            [contour],
            -1,
            255,
            cv2.FILLED
        )

        # Remove boundary pixels
        kernel = np.ones((3, 3), np.uint8)

        inner_mask = cv2.erode(
            object_mask, kernel, iterations=1
        )

        if cv2.countNonZero(inner_mask) > 0:

            object_mask = inner_mask

        # Crop image and mask to the bounding box
        object_roi = frame[y1:y2, x1:x2]

        cropped_mask = object_mask[
            y1:y2, x1:x2
        ]

        if cv2.countNonZero(cropped_mask) > 0:

            colour = detect_colour(
                object_roi, cropped_mask
            )

        # Draw actual object boundary in blue
        cv2.drawContours(
            output,
            [contour],
            -1,
            (255, 0, 0),
            2
        )

    # -------- LABEL AND BOUNDING BOX --------

    label = f"{shape} | {colour} | {source}"

    # Green for YOLO-only detection
    box_colour = (0, 255, 0)

    # Cyan for OpenCV-corrected detection
    if "CV" in source:

        box_colour = (255, 255, 0)

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        box_colour,
        2
    )

    # Draw centre
    cv2.circle(
        output,
        (cx, cy),
        5,
        (0, 0, 255),
        -1
    )

    # Display shape, colour and source
    cv2.putText(
        output,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        box_colour,
        2
    )

    # Display centre coordinates
    cv2.putText(
        output,
        f"({cx}, {cy})",
        (cx + 10, cy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2
    )


# ---------------- WEBCAM ----------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    raise RuntimeError("Could not open webcam")


try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        output = frame.copy()

        # -------- YOLO OBJECT DETECTION --------

        results = model(
            frame,
            conf=0.15,
            imgsz=640,
            verbose=False
        )

        object_count = 0

        for box in results[0].boxes:

            coordinates = tuple(
                map(int, box.xyxy[0].tolist())
            )

            x1, y1, x2, y2 = coordinates

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])

            yolo_shape = model.names[class_id]

            shape = yolo_shape

            source = f"YOLO {confidence:.2f}"

            # -------- GRABCUT SEGMENTATION --------

            contour = extract_contour(
                frame, coordinates
            )

            # -------- OPENCV SHAPE CLASSIFICATION --------

            if contour is not None:

                cv_shape = classify_shape(contour)

                print(
                    f"YOLO: {yolo_shape} | "
                    f"OpenCV: {cv_shape} | "
                    f"Confidence: {confidence:.2f}"
                )

                # Prioritise geometric classification
                # for rectangles and squares
                if cv_shape in ["Rectangle", "Square"]:

                    shape = cv_shape

                    source = "YOLO+CV"

            else:

                print(
                    f"YOLO: {yolo_shape} | "
                    "OpenCV: No contour found"
                )

            # -------- DRAW FINAL DETECTION --------

            draw_detection(
                frame,
                output,
                coordinates,
                shape,
                source,
                contour
            )

            object_count += 1

        # Display total detections
        cv2.putText(
            output,
            f"Objects: {object_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "Hybrid Shape Detection",
            output
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()
