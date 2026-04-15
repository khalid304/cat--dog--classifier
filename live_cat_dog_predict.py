import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("cat_dog_model (4).h5")

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not opened")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Resize frame for model
    img = cv2.resize(frame, (150, 150))

    # Normalize
    img_array = img / 255.0

    # Expand dimensions (1, 150, 150, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array, verbose=0)
    confidence = prediction[0][0]

    # Decide label
    if confidence > 0.5:
        label = f"Dog 🐶 ({confidence:.2f})"
        color = (0, 255, 0)
    else:
        label = f"Cat 🐱 ({1 - confidence:.2f})"
        color = (255, 0, 0)

    # Put text on frame
    cv2.putText(frame, label, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Show frame
    cv2.imshow("Live Detection", frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()