"""
Face recognition with OpenCV's pretrained models (YuNet finds faces, SFace compares them).

Install:    pip install opencv-python numpy
Add person: python face_recognition_app.py add "Ada"
Recognise:  python face_recognition_app.py run
"""
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).parent
KNOWN = BASE / "known_faces"
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DETECTOR = "face_detection_yunet/face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface/face_recognition_sface_2021dec.onnx"
THRESHOLD = 0.363  # cosine similarity; raise it to be stricter


def get_model(path):
    
    target = BASE / Path(path).name
    if not target.exists():
        print("Downloading", target.name, "...")
        temp = target.with_suffix(".part")
        urllib.request.urlretrieve(ZOO + path, temp)
        temp.rename(target)
    return str(target)


detector = cv2.FaceDetectorYN.create(get_model(DETECTOR), "", (320, 320), 0.8)
recognizer = cv2.FaceRecognizerSF.create(get_model(RECOGNIZER), "")


def find_faces(image):
    detector.setInputSize((image.shape[1], image.shape[0]))
    faces = detector.detect(image)[1]
    return [] if faces is None else faces


def embed(image, face):
    """Turn one face into a list of numbers that describes it."""
    return recognizer.feature(recognizer.alignCrop(image, face)).copy()


def open_camera():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        sys.exit("Could not open the webcam.")
    return camera


def add_person(name):
    folder = KNOWN / name
    folder.mkdir(parents=True, exist_ok=True)
    camera = open_camera()
    saved = 0
    print("Press SPACE to take a photo (take about 5), Q to finish.")
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        view = frame.copy()
        faces = find_faces(frame)
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imshow("Add person", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            if len(faces) != 1:
                print("Make sure exactly one face is visible.")
                continue
            number = len(list(folder.glob("*.jpg"))) + 1
            cv2.imwrite(str(folder / f"{number}.jpg"), frame)
            saved += 1
            print("Saved photo", saved)
    camera.release()
    cv2.destroyAllWindows()


def load_known():
    known = []
    for path in KNOWN.glob("*/*"):
        image = cv2.imread(str(path))
        if image is None:
            continue
        faces = find_faces(image)
        if len(faces) == 1:
            known.append((path.parent.name, embed(image, faces[0])))
        else:
            print("Skipped (needs exactly one face):", path)
    return known


def identify(feature, known):
    best_name, best_score = "Unknown", THRESHOLD
    for name, other in known:
        score = recognizer.match(feature, other, cv2.FaceRecognizerSF_FR_COSINE)
        if score >= best_score:
            best_name, best_score = name, score
    return best_name


def run():
    known = load_known()
    if not known:
        sys.exit('No known faces yet. First run: add "YourName"')
    camera = open_camera()
    print("Press Q to quit.")
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        for face in find_faces(frame):
            name = identify(embed(frame, face), known)
            x, y, w, h = face[:4].astype(int)
            colour = (0, 0, 255) if name == "Unknown" else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(frame, name, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
        cv2.imshow("Face recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "add":
        add_person(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "run":
        run()
    else:
        print(__doc__)
