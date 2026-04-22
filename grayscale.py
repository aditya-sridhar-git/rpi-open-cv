import cv2
import numpy as np

# Initialize the webcam (0 = default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit(1)

# Set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Press 'q' to quit, 's' to save a snapshot")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Display both the original and grayscale feeds
    cv2.imshow("Original", frame)
    cv2.imshow("Grayscale", gray)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite("snapshot_gray.jpg", gray)
        cv2.imwrite("snapshot_original.jpg", frame)
        print("Snapshots saved!")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Camera stopped.")
