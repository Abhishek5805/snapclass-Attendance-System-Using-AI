
import streamlit as st
import time
import numpy as np

from PIL import Image

from src.ui.base_layout import (
    style_background_dashboard,
    style_base_layout
)

from src.components.header import header_dashboard
from src.components.footer import footer_dashboard
from src.components.dialog_enroll import enroll_dialog
from src.components.subject_card import subject_card

from src.pipelines.face_pipeline import (
    predict_attendance,
    get_face_embeddings,
    train_classifier
)

from src.pipelines.voice_pipeline import get_voice_embedding

from src.database.db import (
    get_all_students,
    create_student,
    get_student_subjects,
    get_student_attendance,
    unenroll_student_to_subject
)


# =====================================================
# STUDENT DASHBOARD
# =====================================================

def student_dashboard():

    student_data = st.session_state.student_data
    student_id = student_data['student_id']

    c1, c2 = st.columns(
        2,
        vertical_alignment='center',
        gap='xxlarge'
    )

    with c1:
        header_dashboard()

    with c2:

        st.subheader(f"Welcome, {student_data['name']}")

        if st.button(
            "Logout",
            type='secondary',
            key='student_logout_btn',
            shortcut="control+backspace"
        ):

            st.session_state['is_logged_in'] = False
            del st.session_state.student_data

            st.rerun()

    st.space()

    c1, c2 = st.columns(2)

    with c1:
        st.header('Your Enrolled Subjects')

    with c2:

        if st.button(
            'Enroll in Subject',
            type='primary',
            width='stretch',
            key='enroll_subject_btn'
        ):

            enroll_dialog()

    st.divider()

    with st.spinner('Loading your enrolled subjects...'):

        subjects = get_student_subjects(student_id)
        logs = get_student_attendance(student_id)

    # Calculate attendance statistics

    stats_map = {}

    for log in logs:

        sid = log['subject_id']

        if sid not in stats_map:

            stats_map[sid] = {
                "total": 0,
                "attended": 0
            }

        stats_map[sid]['total'] += 1

        if log.get('is_present'):
            stats_map[sid]['attended'] += 1

    # Unenroll button

    def unenroll_button(subject_id, subject_name, subject_code):

        if st.button(
            "Unenroll from this course",
            type="tertiary",
            width="stretch",
            icon=":material/delete_forever:",
            key=f"unenroll_{subject_id}"
        ):

            unenroll_student_to_subject(
                student_id,
                subject_id
            )

            st.toast(
                f"Unenrolled from {subject_name} successfully!"
            )

            st.rerun()

    # Display enrolled subjects

    cols = st.columns(2)

    for i, sub_node in enumerate(subjects):

        sub = sub_node['subjects']

        if not sub:
            continue

        sid = sub['subject_id']

        stats = stats_map.get(
            sid,
            {
                "total": 0,
                "attended": 0
            }
        )

        with cols[i % 2]:

            subject_card(
                name=sub['name'],
                code=sub['subject_code'],
                section=sub['section'],

                stats=[
                    ('📅', 'Total', stats['total']),
                    ('✅', 'Attended', stats['attended'])
                ],

                footer_callback=lambda sid=sid, name=sub['name'], code=sub['subject_code']: unenroll_button(
                    sid,
                    name,
                    code
                )
            )

    footer_dashboard()


# =====================================================
# STUDENT LOGIN AND REGISTRATION
# =====================================================

def student_screen():

    style_background_dashboard()
    style_base_layout()

    # Initialize registration state only once

    if 'show_student_registration' not in st.session_state:
        st.session_state.show_student_registration = False

    # Already logged-in student

    if "student_data" in st.session_state:

        student_dashboard()
        return

    # Header

    c1, c2 = st.columns(
        2,
        vertical_alignment='center',
        gap='xxlarge'
    )

    with c1:
        header_dashboard()

    with c2:

        if st.button(
            "Go back to Home",
            type='secondary',
            key='student_home_back_btn',
            shortcut="control+backspace"
        ):

            st.session_state['login_type'] = None
            st.session_state.show_student_registration = False

            st.rerun()

    st.header(
        'Login using FaceID',
        text_alignment='center'
    )

    st.space()
    st.space()

    # =================================================
    # CAMERA INPUT
    # =================================================

    photo_source = st.camera_input(
        "Position your face in the center",
        key="student_face_camera"
    )

    # =================================================
    # FACE RECOGNITION
    # =================================================

    if photo_source:

        img = np.array(
            Image.open(photo_source).convert("RGB")
        )

        try:

            with st.spinner('AI is scanning your face...'):

                detected, all_ids, num_faces = predict_attendance(img)

            # No face detected

            if num_faces == 0:

                st.session_state.show_student_registration = False

                st.warning(
                    'Face not detected! '
                    'Please position your face properly and try again.'
                )

            # Multiple faces detected

            elif num_faces > 1:

                st.session_state.show_student_registration = False

                st.warning(
                    'Multiple faces detected. '
                    'Please show only one face.'
                )

            # Exactly one face detected

            elif num_faces == 1:

                student = None

                # Find matching student in database

                if detected:

                    detected_id = str(
                        list(detected.keys())[0]
                    )

                    all_students = get_all_students()

                    student = next(
                        (
                            s for s in all_students
                            if str(s['student_id']) == detected_id
                        ),
                        None
                    )

                # Existing student login

                if student:

                    st.session_state.is_logged_in = True
                    st.session_state.user_role = 'student'
                    st.session_state.student_data = student

                    st.session_state.show_student_registration = False

                    st.success(
                        f"Welcome back, {student['name']}!"
                    )

                    time.sleep(1)
                    st.rerun()

                # Unknown person or unmatched student ID

                else:

                    st.session_state.show_student_registration = True

                    st.warning(
                        'Face not recognized! '
                        'Please register as a new student.'
                    )

        except Exception as e:

            st.error(
                f"Face recognition error: {str(e)}"
            )

    # =================================================
    # NEW STUDENT REGISTRATION
    # =================================================

    if st.session_state.show_student_registration:

        with st.container(border=True):

            st.header('Register New Profile')

            new_name = st.text_input(
                "Enter your name",
                placeholder='E.g. Abhishek Shinde',
                key='new_student_name'
            )

            st.subheader('Optional: Voice Enrollment')

            st.info(
                "Enroll your voice for voice-only attendance."
            )

            try:

                audio_data = st.audio_input(
                    'Record a short phrase like '
                    'I am present, My name is Akash.',
                    key='student_voice_input'
                )

            except Exception as e:

                audio_data = None

                st.warning(
                    f'Audio recording is unavailable: {str(e)}'
                )

            # Create student account

            if st.button(
                'Create Account',
                type='primary',
                key='create_student_account_btn'
            ):

                if not new_name.strip():

                    st.warning('Please enter your name!')

                elif photo_source is None:

                    st.warning('Please capture your face first.')

                else:

                    try:

                        with st.spinner('Creating profile...'):

                            # Get face embedding

                            img = np.array(
                                Image.open(photo_source).convert("RGB")
                            )

                            encodings = get_face_embeddings(img)

                            if encodings is None or len(encodings) == 0:

                                st.error(
                                    'Could not capture your facial features. '
                                    'Please take another photo.'
                                )

                            elif len(encodings) > 1:

                                st.error(
                                    'Multiple faces detected. '
                                    'Please capture only your own face.'
                                )

                            else:

                                face_emb = encodings[0].tolist()

                                # Optional voice embedding

                                voice_emb = None

                                if audio_data is not None:

                                    voice_emb = get_voice_embedding(
                                        audio_data.getvalue()
                                    )

                                # Save student in Supabase

                                response_data = create_student(
                                    new_name.strip(),
                                    face_embedding=face_emb,
                                    voice_embedding=voice_emb
                                )

                                if response_data:

                                    # Refresh recognition data

                                    train_classifier()

                                    # Log in new student

                                    st.session_state.student_data = response_data[0]
                                    st.session_state.is_logged_in = True
                                    st.session_state.user_role = 'student'

                                    st.session_state.show_student_registration = False

                                    st.success(
                                        f'Profile created successfully! '
                                        f'Welcome, {new_name}!'
                                    )

                                    time.sleep(1)
                                    st.rerun()

                                else:

                                    st.error(
                                        'Unable to create student profile. '
                                        'Please try again.'
                                    )

                    except Exception as e:

                        st.error(
                            f"Registration failed: {str(e)}"
                        )

    footer_dashboard()
