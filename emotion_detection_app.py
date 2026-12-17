import cv2
from face_recognition_app import find_faces, get_model, recognizer

EMOTIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
model = cv2.dnn.readNet(get_model(
    "facial_expression_recognition/"
    "facial_expression_recognition_mobilefacenet_2022july.onnx"))


def detect_emotion(frame, face):
    aligned = recognizer.alignCrop(frame, face)
    blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112),
                                 (127.5, 127.5, 127.5), swapRB=True)
    model.setInput(blob)
    return EMOTIONS[int(model.forward().argmax())]


camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Press Q to quit.")
while True:
    ok, frame = camera.read()
    if not ok:
        print("No picture from the webcam.")
        break
    for face in find_faces(frame):
        emotion = detect_emotion(frame, face)
        x, y, w, h = face[:4].astype(int)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Emotion detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
camera.release()
cv2.destroyAllWindows()
