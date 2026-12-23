import dlib
import numpy as np
import face_recognition_models
import streamlit as st

from src.database.db import get_all_students

# Lower = stricter, higher = more lenient
MATCH_THRESHOLD = 0.45


@st.cache_resource
def load_dlib_models():
    detector = dlib.get_frontal_face_detector()

    sp = dlib.shape_predictor(
        face_recognition_models.pose_predictor_model_location()
    )

    facerec = dlib.face_recognition_model_v1(
        face_recognition_models.face_recognition_model_location()
    )

    return detector, sp, facerec


def get_face_embeddings(image_np):
    detector, sp, facerec = load_dlib_models()
    faces = detector(image_np, 1)

    encodings = []

    for face in faces:
        shape = sp(image_np, face)
        face_descriptor = facerec.compute_face_descriptor(image_np, shape, 1)  # 128 values
        encodings.append(np.array(face_descriptor))

    return encodings


@st.cache_resource
def get_trained_model():
    X = []
    y = []

    for student in get_all_students() or []:
        embedding = student.get('face_embedding')
        if embedding:
            X.append(np.array(embedding))
            y.append(int(student.get('student_id')))

    if not X:
        return None

    return {'X': X, 'y': y}


def train_classifier():
    # Reload stored faces after a new registration
    get_trained_model.clear()
    return bool(get_trained_model())


def predict_attendance(class_image_np):
    encodings = get_face_embeddings(class_image_np)
    detected_student = {}

    model_data = get_trained_model()

    if not model_data:
        return detected_student, [], len(encodings)

    X_train = model_data['X']
    y_train = model_data['y']

    for encoding in encodings:
        distances = [np.linalg.norm(x - encoding) for x in X_train]
        best = int(np.argmin(distances))

        print("Closest ID:", y_train[best], "Distance:", distances[best])

        if distances[best] <= MATCH_THRESHOLD:
            detected_student[y_train[best]] = True

    all_students = sorted(set(y_train))

    return detected_student, all_students, len(encodings)
