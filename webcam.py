import cv2
import numpy as np
import tensorflow as tf

# 1. Load your trained model
print("Loading model...")
model = tf.keras.models.load_model('emotion_model.keras')

# 2. Load OpenCV's built-in face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Define emotion categories
class_names = ['Angry', 'Disgusted', 'Fearful', 'Happy', 'Neutral', 'Sad', 'Surprised']

# 3. Connect to your default webcam (0 is usually the built-in webcam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open your webcam.")
    exit()

print("Webcam started! Look at the camera. Press 'q' on your keyboard to quit.")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Failed to read from camera.")
        break

    # Convert the color frame to grayscale (face detector and our model expect grayscale)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the image
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Crop the region of the face from the grayscale frame
        roi_gray = gray_frame[y:y+h, x:x+w]
        
        # Resize face to 48x48 pixels to match our model's input size
        roi_gray_resized = cv2.resize(roi_gray, (48, 48))
        
        # Format the image array for TensorFlow (batch_size=1, height=48, width=48, channels=1)
        img_pixels = tf.keras.utils.img_to_array(roi_gray_resized)
        img_pixels = np.expand_dims(img_pixels, axis=0)

        # Make the prediction (verbose=0 keeps the console clean)
        predictions = model.predict(img_pixels, verbose=0)
        max_index = int(np.argmax(predictions[0]))
        predicted_emotion = class_names[max_index]
        confidence = predictions[0][max_index] * 100

        # Draw a green bounding box around the detected face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Write the emotion label and confidence above the bounding box
        label = f"{predicted_emotion} ({confidence:.1f}%)"
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Display the live video feed in a window
    cv2.imshow('Real-time Emotion Detection', frame)

    # Stop the program if the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close the window
cap.release()
cv2.destroyAllWindows()