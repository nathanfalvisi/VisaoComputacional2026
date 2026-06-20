import cv2

from detectors import FaceDetector
from detectors import FaceLandmarker
from utils import estimate_attention


image = cv2.imread("test.jpeg")

if image is None:
    raise FileNotFoundError(
        "Could not load test.jpeg"
    )

face_detector = FaceDetector()
landmarker = FaceLandmarker()

faces = face_detector.detect(image)

print(f"Faces detected: {len(faces)}")

for idx, face in enumerate(faces):
    x, y, w, h = face[:4].astype(int)

    x = max(0, x)
    y = max(0, y)

    face_crop = image[
        y:y + h,
        x:x + w
    ]

    if face_crop.size == 0:
        continue

    result = landmarker.detect(face_crop)

    status = "UNKNOWN"

    if result.face_landmarks:
        status = estimate_attention(
            result.face_landmarks[0]
        )

    print(
        f"Face {idx}: {status}"
    )

    print(
    f"Face {idx}: {w}x{h}"
    )

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        status,
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

cv2.imwrite(
    "attendance_result.jpg",
    image
)