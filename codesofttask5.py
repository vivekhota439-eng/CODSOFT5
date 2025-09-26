import cv2
import face_recognition

# -----------------------------
# STEP 1: Load known faces
# -----------------------------
known_face_encodings = []
known_face_names = []

# Example: Add known people (replace with your own images)
elon_image = face_recognition.load_image_file("elon.jpg")
elon_encoding = face_recognition.face_encodings(elon_image)[0]
known_face_encodings.append(elon_encoding)
known_face_names.append("Elon Musk")

bill_image = face_recognition.load_image_file("bill.jpg")
bill_encoding = face_recognition.face_encodings(bill_image)[0]
known_face_encodings.append(bill_encoding)
known_face_names.append("Bill Gates")

# -----------------------------
# STEP 2: Start Webcam
# -----------------------------
video_capture = cv2.VideoCapture(0)

print("✅ Press 'Q' to quit...")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convert frame BGR → RGB (face_recognition needs RGB)
    rgb_frame = frame[:, :, ::-1]

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    # -----------------------------
    # STEP 3: Recognition
    # -----------------------------
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        if True in matches:
            first_match_index = matches.index(True)
            name = known_face_names[first_match_index]

        # Draw bounding box + name
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Show video feed
    cv2.imshow("Face Detection & Recognition", frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
