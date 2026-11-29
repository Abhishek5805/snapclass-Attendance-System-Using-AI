
import dlib
import numpy as np
import face_recognition_models
import streamlit as st

from src.database.db import get_all_students


# Recognition settings
FACE_DISTANCE_THRESHOLD = 0.50
AMBIGUITY_MARGIN = 0.05


# =====================================================
# LOAD DLIB MODELS
# =====================================================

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


# =====================================================
# EXTRACT FACE EMBEDDINGS
# =====================================================

def get_face_embeddings(image_np):

    detector, sp, facerec = load_dlib_models()

    # Ensure image is RGB
    image_np = np.ascontiguousarray(
        image_np.astype(np.uint8)
    )

    faces = detector(image_np, 1)

    encodings = []

    for face in faces:

        shape = sp(image_np, face)

        face_descriptor = facerec.compute_face_descriptor(
            image_np,
            shape,
            1
        )

        encoding = np.array(
            face_descriptor,
            dtype=np.float64
        )

        encodings.append(encoding)

    return encodings


# =====================================================
# LOAD REGISTERED STUDENT EMBEDDINGS
# =====================================================

@st.cache_resource
def get_trained_model():

    X = []
    y = []

    student_db = get_all_students()

    if not student_db:
        return None

    for student in student_db:

        embedding = student.get('face_embedding')
        student_id = student.get('student_id')

        if embedding is None or student_id is None:
            continue

        try:

            embedding = np.asarray(
                embedding,
                dtype=np.float64
            )

            # Every face embedding must contain 128 values
            if embedding.shape != (128,):
                continue

            if not np.all(np.isfinite(embedding)):
                continue

            X.append(embedding)
            y.append(student_id)

        except (ValueError, TypeError):
            continue

    if not X:
        return None

    return {
        'X': X,
        'y': y
    }


# =====================================================
# REFRESH FACE RECOGNITION DATA
# =====================================================

def train_classifier():

    # Clear cached student embeddings
    get_trained_model.clear()

    model_data = get_trained_model()

    return model_data is not None


# =====================================================
# FACE RECOGNITION
# =====================================================

def predict_attendance(class_image_np):

    encodings = get_face_embeddings(class_image_np)

    detected_student = {}

    model_data = get_trained_model()

    if model_data is None:

        return detected_student, [], len(encodings)

    X_train = model_data['X']
    y_train = model_data['y']

    all_students = list(dict.fromkeys(y_train))

    # Check every detected face
    for encoding in encodings:

        if encoding.shape != (128,):
            continue

        # Calculate distance against every registered student
        distances = np.linalg.norm(
            np.asarray(X_train) - encoding,
            axis=1
        )

        # Find nearest stored embedding
        sorted_indices = np.argsort(distances)

        best_index = sorted_indices[0]

        best_distance = float(distances[best_index])

        best_student_id = y_train[best_index]

        # Reject if the nearest match is too far away
        if best_distance > FACE_DISTANCE_THRESHOLD:
            continue

        # Check whether another student is almost equally close
        if len(sorted_indices) > 1:

            second_index = sorted_indices[1]

            second_student_id = y_train[second_index]

            second_distance = float(distances[second_index])

            # Only reject ambiguity between different students
            if second_student_id != best_student_id:

                if second_distance - best_distance < AMBIGUITY_MARGIN:
                    continue

        # Accept the verified match
        detected_student[best_student_id] = True

    return detected_student, all_students, len(encodings)
