1. Face recognition
python face_recognition_app.py add "YourName"   # Space = take photo, Q = finish
python face_recognition_app.py run              # Q = quit

Photos are saved in known_faces/ and are not included in this repository. OpenCV's YuNet model finds faces, and its SFace model turns each face into numbers that are compared with the saved photos. If strangers are matched to a name, raise THRESHOLD in the script.

Limitation: it can be fooled by a photo of a person, so do not use it for security.

2. Emotion detection
python emotion_detection_app.py

Uses a pretrained model to label faces as angry, disgust, fearful, happy, neutral, sad or surprised. It guesses from the expression, not the person's real feelings, and it is less accurate in poor light.

train_emotion.py is a work in progress for fine-tuning on African faces (such as MUTFER2024). It is not finished, and the webcam app does not use it yet.
