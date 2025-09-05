import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load the emotion detection model
model = load_model("/Users/mj/Desktop/aiproject/emotion_model.hdf5", compile=False)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as face_detection:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to RGB (MediaPipe uses RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)

        if results.detections:
            for detection in results.detections:
                # Get bounding box
                bboxC = detection.location_data.relative_bounding_box
                h, w, c = frame.shape
                x = int(bboxC.xmin * w)
                y = int(bboxC.ymin * h)
                box_w = int(bboxC.width * w)
                box_h = int(bboxC.height * h)

                # Ensure coordinates are within the frame
                x = max(0, x)
                y = max(0, y)

                # Extract face ROI in grayscale
                roi_gray = cv2.cvtColor(frame[y:y + box_h, x:x + box_w], cv2.COLOR_BGR2GRAY)

                if roi_gray.size != 0:
                    roi_gray = cv2.resize(roi_gray, (64, 64), interpolation=cv2.INTER_AREA)
                    roi = roi_gray.astype("float") / 255.0
                    roi = np.reshape(roi, (1, 64, 64, 1))

                    # Predict emotion
                    prediction = model.predict(roi)[0]
                    label = emotion_labels[prediction.argmax()]

                    # Draw bounding box & label
                    cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (255, 0, 0), 2)
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        cv2.imshow('Emotion Detector', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
