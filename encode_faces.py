import face_recognition
import pickle
import os
import cv2

# Path to the directory containing images of known people
path = 'known_faces'
known_encodings = []
known_names = []

print("[INFO] Encoding faces...")
for person_name in os.listdir(path):
    person_dir = os.path.join(path, person_name)
    if os.path.isdir(person_dir):
        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            image = face_recognition.load_image_file(image_path)
            # Generate the 128-d encoding for the face [2, 11]
            encoding = face_recognition.face_encodings(image)
            known_encodings.append(encoding)
            known_names.append(person_name)

# Save the encodings to a file for later use [5]
data = {"encodings": known_encodings, "names": known_names}
with open("encodings.pickle", "wb") as f:
    f.write(pickle.dumps(data))
print("[INFO] Encodings saved successfully.")
