import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import GestureRecognizer, GestureRecognizerOptions

HAND_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4),
    (5, 1), (5,6), (6,7), (7,8),
    (5,9), (9,10), (10,11), (11,12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20),
    (0,17)
]

base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
options = GestureRecognizerOptions(
    base_options=base_options,
    num_hands=1
)
detector = GestureRecognizer.create_from_options(options)

webcam = cv2.VideoCapture(0)
if not webcam.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = webcam.read()
    if not ret:
        print("Warning: failed to read frame from webcam.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = detector.recognize(mp_image)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            if result.gestures and len(result.gestures[0]) > 0:
                gesture = result.gestures[0][0].category_name
                cv2.putText(frame, gesture, (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

            h, w, _ = frame.shape
            pts = []
            for lm in hand:
                x, y = int(lm.x * w), int(lm.y * h)
                pts.append((x, y))
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            for start, end in HAND_CONNECTIONS:
                cv2.line(frame, pts[start], pts[end], (0, 255, 0), 2)

    cv2.imshow("Hand Checker", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

webcam.release()
cv2.destroyAllWindows()