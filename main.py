import cv2
import face_recognition
import pickle
import pandas as pd
from datetime import datetime

# Load the saved encodings [5]
print("[INFO] Loading encodings...")
data = pickle.loads(open("encodings.pickle", "rb").read())

def mark_attendance(name):
    # Log attendance with a timestamp in a CSV file [4, 13, 15]
    with open('attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = [line.split(',') for line in myDataList]
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%Y-%m-%d %H:%M:%S')
            f.writelines(f'\n{name},{dtString}')

# Initialize webcam [4, 12, 14]
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    # Convert frame to RGB for face_recognition library [12]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect and encode faces in the current frame [2, 12, 14]
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        # Compare captured face with known encodings [12, 16]
        matches = face_recognition.compare_faces(data["encodings"], face_encoding)
        name = "Unknown"

        if True in matches:
            first_match_index = matches.index(True)
            name = data["names"][first_match_index]
            mark_attendance(name) [13, 16]

        # Draw a bounding box around the face [12, 15, 17]
        top, right, bottom, left = face_location
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    cv2.imshow('Smart Attendance System', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
