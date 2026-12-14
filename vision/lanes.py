import cv2
import numpy as np

def detect_lanes(frame):
    """Basic Canny + Hough lane-like line visualization. Not a lane-departure system."""
    image = frame.copy()
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    polygon = np.array([[
        (int(w * 0.08), h),
        (int(w * 0.42), int(h * 0.55)),
        (int(w * 0.58), int(h * 0.55)),
        (int(w * 0.95), h)
    ]], dtype=np.int32)
    cv2.fillPoly(mask, polygon, 255)
    roi = cv2.bitwise_and(edges, mask)
    lines = cv2.HoughLinesP(
        roi, 1, np.pi / 180, threshold=35,
        minLineLength=max(25, w // 12), maxLineGap=45
    )
    overlay = image.copy()
    found = lines is not None
    if found:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 4)
    output = cv2.addWeighted(image, 0.75, overlay, 0.8, 0)
    return output, found
