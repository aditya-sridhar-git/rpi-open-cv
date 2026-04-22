import cv2
import numpy as np
from PIL import Image
from util import FaceDetector, HSEmotionRecognizer, draw_emotion_bars

# Load models
detector = FaceDetector('./weights/detection.onnx')
fer = HSEmotionRecognizer('./weights/emotion.onnx')

# Load image
image_path = "image3.png"
frame = cv2.imread(image_path)

image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
boxes = detector.detect(image, (640, 640))

if boxes is not None:
    for box in boxes.astype('int32'):
        x1, y1, x2, y2 = box[:4]

        face = image[y1:y2, x1:x2]
        face = cv2.resize(face, (224, 224))

        emotion, scores = fer.predict_emotions(face, logits=False)

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, emotion, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        draw_emotion_bars(fer, frame, scores, (x2 + 10, y1))

# Show result
cv2.imshow("Result", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save output
cv2.imwrite("output.jpg", frame)
