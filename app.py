import os
import json
import base64
import sqlite3
import re
import numpy as np
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_from_directory, make_response
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_bcrypt import Bcrypt
import cv2
try:
    import face_recognition
except ImportError:
    face_recognition = None

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_super_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///centralized_attendance.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'warning'

PH_TIMEZONE = ZoneInfo("Asia/Manila")

FACE_MATCH_THRESHOLD = 0.48
MIN_MATCH_MARGIN = 0.06
MIN_FACE_SIZE_PX = 90
MIN_LAPLACIAN_VARIANCE = 35.0
ATTENDANCE_COOLDOWN_MINUTES = 5


def get_ph_now():
    return datetime.now(PH_TIMEZONE)


def normalize_scanner_subject(raw_subject):
    return (raw_subject or '').strip()


def normalize_year_section(raw_ys, default_section='BSCS 4-C'):
    val = (raw_ys or '').strip()
    if not val:
        return default_section
    compact = re.sub(r'\s+', ' ', val).strip()
    m = re.search(r'(?:bscs\s*)?([1-4])\s*[-–—]?\s*([a-cA-C])', compact, re.IGNORECASE)
    if m:
        return f"BSCS {m.group(1)}-{m.group(2).upper()}"
    return compact


def format_course_section(course, year_section):
    crs = (course or '').strip()
    sec = (year_section or '').strip()
    combined = f"{crs} {sec}".strip()
    parts = combined.split()
    if len(parts) >= 2 and parts[0].upper() == parts[1].upper():
        return ' '.join(parts[1:])
    return combined or 'N/A'


def get_subject_schedules_map():
    schedule_map = {}
    all_scheds = ClassSchedule.query.order_by(ClassSchedule.id.desc()).all()
    for s in all_scheds:
        subj = (s.subject_name or '').strip()
        if not subj:
            continue
        start_str = s.start_time.strftime('%I:%M %p') if s.start_time else ''
        end_str = s.end_time.strftime('%I:%M %p') if s.end_time else ''
        time_str = f"{start_str} - {end_str}".strip(' -')
        days_str = (s.schedule_days or '').strip()
        combined = f"{days_str} • {time_str}".strip(' •') if (days_str or time_str) else 'No schedule set'

        key = subj.lower()
        if key not in schedule_map:
            schedule_map[key] = {
                'subject': subj,
                'days': days_str,
                'start_time': start_str,
                'end_time': end_str,
                'time': time_str,
                'schedule_text': combined,
                'section': format_course_section(s.course, s.section or s.year_level),
                'teacher_name': s.teacher_name or 'TBA'
            }
    return schedule_map


def decode_base64_image(image_data):
    if not image_data or not isinstance(image_data, str):
        return None
    if ',' in image_data:
        image_data = image_data.split(',', 1)[1]
    try:
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def assess_frame_liveness_and_quality(img_bgr, face_location=None):
    if img_bgr is None or img_bgr.size == 0:
        return False, "Invalid or empty camera frame."

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    if mean_brightness < 25.0:
        return False, "Lighting is too dark. Please move to a well-lit area."
    if mean_brightness > 245.0:
        return False, "Lighting is too bright or has heavy glare."

    crop_gray = gray
    if face_location is not None:
        top, right, bottom, left = face_location
        h, w = gray.shape
        t = max(0, top)
        b = min(h, bottom)
        l = max(0, left)
        r = min(w, right)

        face_w = r - l
        face_h = b - t
        if face_w < MIN_FACE_SIZE_PX or face_h < MIN_FACE_SIZE_PX:
            return False, "Face is too small or too far from the camera. Move closer."

        ratio = face_h / max(1.0, float(face_w))
        if ratio < 0.75 or ratio > 1.55:
            return False, "Face angle or proportion is invalid. Face the camera directly."

        if b > t and r > l:
            crop_gray = gray[t:b, l:r]

    sharpness = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
    if sharpness < MIN_LAPLACIAN_VARIANCE:
        return False, "Image is too blurry or possibly a low-quality screen/photo. Hold still."

    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat_std = float(np.std(img_hsv[:, :, 1]))
    if sat_std < 6.0:
        return False, "Low color depth detected. Ensure live face is presented directly to camera."

    return True, "OK"


def compute_server_face_measurement(rgb_img, face_location):
    if face_recognition is None:
        return None
    try:
        landmarks_list = face_recognition.face_landmarks(rgb_img, face_locations=[face_location])
        if not landmarks_list:
            return None
        lm = landmarks_list[0]
        top, right, bottom, left = face_location
        box_w = max(1.0, float(right - left))
        box_h = max(1.0, float(bottom - top))

        def avg_pts(pts):
            if not pts:
                return None
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return (sum(xs) / len(xs), sum(ys) / len(ys))

        le = avg_pts(lm.get('left_eye'))
        re = avg_pts(lm.get('right_eye'))
        nose_tip = avg_pts(lm.get('nose_tip'))
        top_lip = avg_pts(lm.get('top_lip'))
        bottom_lip = avg_pts(lm.get('bottom_lip'))

        if not (le and re and nose_tip and top_lip and bottom_lip):
            return None

        mouth = ((top_lip[0] + bottom_lip[0]) * 0.5, (top_lip[1] + bottom_lip[1]) * 0.5)
        eye_center = ((le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5)

        eye_dist = float(np.hypot(re[0] - le[0], re[1] - le[1]))
        eye_to_nose = float(np.hypot(nose_tip[0] - eye_center[0], nose_tip[1] - eye_center[1]))
        nose_to_mouth = float(np.hypot(mouth[0] - nose_tip[0], mouth[1] - nose_tip[1]))

        return {
            'eye_to_width_ratio': round(eye_dist / box_w, 4),
            'eye_to_nose_ratio': round(eye_to_nose / box_h, 4),
            'nose_to_mouth_ratio': round(nose_to_mouth / box_h, 4),
            'box_wh_ratio': round(box_w / box_h, 4)
        }
    except Exception:
        return None


def validate_face_measurement(measurement):
    if not isinstance(measurement, dict):
        return True, "No client measurement provided"
    try:
        ew = float(measurement.get('eye_to_width_ratio') or 0.0)
        en = float(measurement.get('eye_to_nose_ratio') or 0.0)
        nm = float(measurement.get('nose_to_mouth_ratio') or 0.0)
    except (TypeError, ValueError):
        return False, "Invalid facial measurement values."

    if not (0.22 <= ew <= 0.68 and 0.14 <= en <= 0.52 and 0.10 <= nm <= 0.48):
        return False, "Facial measurement proportions do not match a valid frontal face. Face the camera squarely."
    return True, "OK"


def parse_embedding(embedding_json):
    if not embedding_json:
        return None
    try:
        arr = np.array(json.loads(embedding_json), dtype=np.float64)
        return arr if arr.shape == (128,) else None
    except Exception:
        return None


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=True)
    facebook_id = db.Column(db.String(120), unique=True, nullable=True)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    full_name = db.Column(db.String(100), nullable=False)
    assigned_section = db.Column(db.String(50), nullable=True)
    subject = db.Column(db.String(100), nullable=True)


class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.String(20), unique=True, nullable=False)
    first_name = db.Column(db.String(50), nullable=False)
    last_name = db.Column(db.String(50), nullable=False)
    course = db.Column(db.String(100), nullable=False, default='BSCS')
    year_section = db.Column(db.String(20), nullable=False)
    gender = db.Column(db.String(10), nullable=False, default='Male')
    photo_path = db.Column(db.String(255), nullable=True)
    face_embedding = db.Column(db.Text, nullable=True)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=get_ph_now)
    attendances = db.relationship('Attendance', backref='student', lazy=True, cascade="all, delete-orphan")


class ClassSchedule(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    subject_name = db.Column(db.String(100), nullable=False)
    year_level = db.Column(db.String(50), nullable=False, default='BSCS 1st Year')
    section = db.Column(db.String(50), nullable=False, default='BSCS 1-A')
    course = db.Column(db.String(100), nullable=False, default='BSCS')
    schedule_days = db.Column(db.String(20), nullable=False, default='MWF')
    start_time = db.Column(db.Time, nullable=False, default=time(7, 30))
    end_time = db.Column(db.Time, nullable=False, default=time(17, 0))
    teacher_name = db.Column(db.String(100), nullable=True, default='TBA')


class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_db_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=get_ph_now)
    status = db.Column(db.String(20), nullable=False)
    method = db.Column(db.String(30), default='Face Recognition')
    subject = db.Column(db.String(100), nullable=True, default='General')


class AuditLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    action = db.Column(db.String(255), nullable=False)
    timestamp = db.Column(db.DateTime, default=get_ph_now)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


def role_required(*roles):
    def wrapper(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for('login'))
            if current_user.role not in roles:
                flash("Access Denied.", "danger")
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return wrapper


def ensure_schema_columns():
    db_path = os.path.join(BASE_DIR, 'instance', 'centralized_attendance.db')
    if not os.path.exists(db_path):
        db_path = os.path.join(BASE_DIR, 'centralized_attendance.db')
    if not os.path.exists(db_path):
        return

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()

        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='class_schedule'")
        if cur.fetchone():
            cur.execute("PRAGMA table_info(class_schedule)")
            cols = [row[1] for row in cur.fetchall()]
            if 'section' not in cols:
                cur.execute("ALTER TABLE class_schedule ADD COLUMN section VARCHAR(50) NOT NULL DEFAULT 'BSCS 1-A'")
                conn.commit()

        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='user'")
        if cur.fetchone():
            cur.execute("PRAGMA table_info(user)")
            user_cols = [row[1] for row in cur.fetchall()]
            if 'email' not in user_cols:
                cur.execute("ALTER TABLE user ADD COLUMN email VARCHAR(120)")
                conn.commit()
    finally:
        conn.close()


def clean_non_student_records():
    changed = False
    for st in Student.query.filter_by(is_active=True).all():
        sid_lower = (st.student_id or '').strip().lower()
        fname_lower = (st.first_name or '').strip().lower()
        if sid_lower.startswith('logo_') or sid_lower == 'school_bg' or fname_lower == 'registered':
            st.is_active = False
            changed = True
    if changed:
        db.session.commit()


@app.route('/sw.js')
def service_worker():
    response = make_response(send_from_directory(os.path.join(BASE_DIR, 'static'), 'sw.js', mimetype='application/javascript'))
    response.headers['Service-Worker-Allowed'] = '/'
    response.headers['Cache-Control'] = 'no-cache'
    return response


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email_input = (request.form.get('email') or request.form.get('username') or '').strip().lower()
        password_input = request.form.get('password') or ''

        user = User.query.filter(
            (User.email.ilike(email_input)) | (User.username.ilike(email_input))
        ).first()

        if user and bcrypt.check_password_hash(user.password, password_input):
            login_user(user)
            return redirect(url_for('dashboard'))
        flash("Invalid email or password.", "danger")
    return render_template('login.html')


@app.route('/register-account', methods=['POST'])
def register_account():
    email = (request.form.get('email') or '').strip().lower()
    password = request.form.get('password', '')
    role = request.form.get('role', 'Student')

    email_regex = r"^[^\s@]+@[^\s@]+\.[^\s@]+$"
    if not re.match(email_regex, email):
        flash("Please enter a valid email address.", "danger")
        return redirect(url_for('login'))

    strong_pass_regex = r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]{8,}$"
    if not re.match(strong_pass_regex, password):
        flash("Password is too weak. Must contain Uppercase, Lowercase, Number, Special Character, and 8+ characters.", "danger")
        return redirect(url_for('login'))

    existing_user = User.query.filter(
        (User.email.ilike(email)) | (User.username.ilike(email))
    ).first()
    if existing_user:
        flash("Email is already registered. Please log in or use another email.", "danger")
        return redirect(url_for('login'))

    base_username = re.sub(r'[^a-zA-Z0-9_]', '_', email.split('@')[0])[:40] or 'user'
    candidate_username = base_username
    counter = 1
    while User.query.filter_by(username=candidate_username).first() is not None:
        candidate_username = f"{base_username[:35]}_{counter}"
        counter += 1

    hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
    display_name = email.split('@')[0].replace('.', ' ').replace('_', ' ').title()

    new_user = User(
        username=candidate_username,
        email=email,
        password=hashed_password,
        role=role,
        full_name=display_name
    )

    try:
        db.session.add(new_user)
        db.session.commit()
        flash("Account created successfully! You can now log in using your email.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"Error creating account: {str(e)}", "danger")

    return redirect(url_for('login'))


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


@app.route('/')
@login_required
def dashboard():
    clean_non_student_records()
    total_students = Student.query.filter_by(is_active=True).count()
    male_count = Student.query.filter_by(is_active=True, gender='Male').count()
    female_count = Student.query.filter_by(is_active=True, gender='Female').count()

    ph_now = get_ph_now()
    ph_now_date = ph_now.date()
    today_day_str = ph_now.strftime('%a')

    start_dt = datetime.combine(ph_now_date, datetime.min.time(), tzinfo=PH_TIMEZONE)
    end_dt = datetime.combine(ph_now_date, datetime.max.time(), tzinfo=PH_TIMEZONE)

    schedules_today = ClassSchedule.query.all()
    active_year_levels_today = set()

    for sched in schedules_today:
        days = sched.schedule_days.upper()
        if today_day_str == 'Mon' and ('M' in days or 'MON' in days):
            active_year_levels_today.add(sched.year_level)
        elif today_day_str == 'Tue' and ('T' in days or 'TUE' in days or 'TTH' in days):
            active_year_levels_today.add(sched.year_level)
        elif today_day_str == 'Wed' and ('W' in days or 'WED' in days):
            active_year_levels_today.add(sched.year_level)
        elif today_day_str == 'Thu' and ('TH' in days or 'THU' in days or 'TTH' in days):
            active_year_levels_today.add(sched.year_level)
        elif today_day_str == 'Fri' and ('F' in days or 'FRI' in days):
            active_year_levels_today.add(sched.year_level)
        elif 'MON-FRI' in days and today_day_str in ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']:
            active_year_levels_today.add(sched.year_level)

    if active_year_levels_today:
        expected_students = Student.query.filter(
            Student.is_active == True,
            Student.year_section.in_(list(active_year_levels_today))
        ).all()
    else:
        expected_students = Student.query.filter_by(is_active=True).all()

    students_expected_today = len(expected_students)
    expected_male_today = sum(1 for s in expected_students if s.gender == 'Male')
    expected_female_today = sum(1 for s in expected_students if s.gender == 'Female')

    present_ids_rows = db.session.query(Attendance.student_db_id).join(Student).filter(
        Student.is_active == True,
        Attendance.timestamp >= start_dt,
        Attendance.timestamp <= end_dt,
        Attendance.status == 'Present'
    ).distinct().all()
    present_ids = {r[0] for r in present_ids_rows}

    late_ids_rows = db.session.query(Attendance.student_db_id).join(Student).filter(
        Student.is_active == True,
        Attendance.timestamp >= start_dt,
        Attendance.timestamp <= end_dt,
        Attendance.status == 'Late'
    ).distinct().all()
    late_ids = {r[0] for r in late_ids_rows}

    attended_ids = present_ids.union(late_ids)
    present_count = len(attended_ids)
    today_absent = max(0, students_expected_today - present_count)

    present_male = Student.query.filter(Student.id.in_(list(present_ids)), Student.is_active == True, Student.gender == 'Male').count() if present_ids else 0
    present_female = Student.query.filter(Student.id.in_(list(present_ids)), Student.is_active == True, Student.gender == 'Female').count() if present_ids else 0

    late_male = Student.query.filter(Student.id.in_(list(late_ids)), Student.is_active == True, Student.gender == 'Male').count() if late_ids else 0
    late_female = Student.query.filter(Student.id.in_(list(late_ids)), Student.is_active == True, Student.gender == 'Female').count() if late_ids else 0

    attended_male = Student.query.filter(Student.id.in_(list(attended_ids)), Student.is_active == True, Student.gender == 'Male').count() if attended_ids else 0
    attended_female = Student.query.filter(Student.id.in_(list(attended_ids)), Student.is_active == True, Student.gender == 'Female').count() if attended_ids else 0

    absent_male = max(0, expected_male_today - attended_male)
    absent_female = max(0, expected_female_today - attended_female)

    recent_logs = Attendance.query.join(Student).filter(Student.is_active == True).order_by(Attendance.timestamp.desc()).limit(10).all()

    start_of_week = ph_now_date - timedelta(days=ph_now_date.weekday())
    temp_dates = [start_of_week + timedelta(days=i) for i in range(5)]

    weekly_labels = []
    weekly_present = []
    weekly_late = []
    weekly_absent = []
    weekly_details = []

    for target_date in temp_dates:
        day_label = target_date.strftime('%a')
        weekly_labels.append(day_label)

        if target_date > ph_now_date:
            p_count = 0
            l_count = 0
            a_count = 0
            day_detail = {
                'day': day_label,
                'present_male': 0, 'present_female': 0,
                'absent_male': 0, 'absent_female': 0,
                'late_male': 0, 'late_female': 0
            }
        else:
            w_start = datetime.combine(target_date, datetime.min.time(), tzinfo=PH_TIMEZONE)
            w_end = datetime.combine(target_date, datetime.max.time(), tzinfo=PH_TIMEZONE)

            p_rows = db.session.query(Attendance.student_db_id).join(Student).filter(
                Student.is_active == True,
                Attendance.timestamp >= w_start,
                Attendance.timestamp <= w_end,
                Attendance.status == 'Present'
            ).distinct().all()
            p_set = {r[0] for r in p_rows}

            l_rows = db.session.query(Attendance.student_db_id).join(Student).filter(
                Student.is_active == True,
                Attendance.timestamp >= w_start,
                Attendance.timestamp <= w_end,
                Attendance.status == 'Late'
            ).distinct().all()
            l_set = {r[0] for r in l_rows}

            att_set = p_set.union(l_set)
            p_count = len(p_set)
            l_count = len(l_set)
            a_count = max(0, total_students - len(att_set))

            pm = Student.query.filter(Student.id.in_(list(p_set)), Student.is_active == True, Student.gender == 'Male').count() if p_set else 0
            pf = Student.query.filter(Student.id.in_(list(p_set)), Student.is_active == True, Student.gender == 'Female').count() if p_set else 0

            lm = Student.query.filter(Student.id.in_(list(l_set)), Student.is_active == True, Student.gender == 'Male').count() if l_set else 0
            lf = Student.query.filter(Student.id.in_(list(l_set)), Student.is_active == True, Student.gender == 'Female').count() if l_set else 0

            am_att = Student.query.filter(Student.id.in_(list(att_set)), Student.is_active == True, Student.gender == 'Male').count() if att_set else 0
            af_att = Student.query.filter(Student.id.in_(list(att_set)), Student.is_active == True, Student.gender == 'Female').count() if att_set else 0

            am = max(0, male_count - am_att)
            af = max(0, female_count - af_att)

            day_detail = {
                'day': day_label,
                'present_male': pm, 'present_female': pf,
                'absent_male': am, 'absent_female': af,
                'late_male': lm, 'late_female': lf
            }

        weekly_present.append(p_count)
        weekly_late.append(l_count)
        weekly_absent.append(a_count)
        weekly_details.append(day_detail)

    sections = db.session.query(Student.year_section).filter_by(is_active=True).distinct().all()
    section_labels = [s[0] for s in sections] if sections else ["BSCS 4-C"]
    section_present = []
    section_late = []
    section_absent = []

    for sec in section_labels:
        sec_students = Student.query.filter_by(year_section=sec, is_active=True).all()
        sec_student_ids = [st.id for st in sec_students]
        if sec_student_ids:
            s_present = db.session.query(Attendance.student_db_id).filter(
                Attendance.student_db_id.in_(sec_student_ids),
                Attendance.timestamp >= start_dt,
                Attendance.timestamp <= end_dt,
                Attendance.status == 'Present'
            ).distinct().count()

            s_late = db.session.query(Attendance.student_db_id).filter(
                Attendance.student_db_id.in_(sec_student_ids),
                Attendance.timestamp >= start_dt,
                Attendance.timestamp <= end_dt,
                Attendance.status == 'Late'
            ).distinct().count()

            s_attended = db.session.query(Attendance.student_db_id).filter(
                Attendance.student_db_id.in_(sec_student_ids),
                Attendance.timestamp >= start_dt,
                Attendance.timestamp <= end_dt,
                Attendance.status.in_(['Present', 'Late'])
            ).distinct().count()

            s_absent = max(0, len(sec_student_ids) - s_attended)
        else:
            s_present = 0
            s_late = 0
            s_absent = 0

        section_present.append(s_present)
        section_late.append(s_late)
        section_absent.append(s_absent)

    instructors = User.query.filter_by(role='Teacher').all()
    all_students_active = Student.query.filter_by(is_active=True).order_by(Student.last_name.asc()).all()

    return render_template('dashboard.html',
                           total_students=total_students,
                           male_count=male_count,
                           female_count=female_count,
                           present_count=present_count,
                           absent_count=today_absent,
                           present_male=present_male,
                           present_female=present_female,
                           absent_male=absent_male,
                           absent_female=absent_female,
                           late_male=late_male,
                           late_female=late_female,
                           recent_logs=recent_logs,
                           weekly_labels=weekly_labels,
                           weekly_present=weekly_present,
                           weekly_late=weekly_late,
                           weekly_absent=weekly_absent,
                           weekly_details=weekly_details,
                           section_labels=section_labels,
                           section_present=section_present,
                           section_late=section_late,
                           section_absent=section_absent,
                           instructors=instructors,
                           students=all_students_active)


@app.route('/register-face')
@login_required
@role_required('Administrator')
def register_face():
    return render_template('face_registration.html')


@app.route('/api/register-face', methods=['POST'])
@login_required
@role_required('Administrator')
def api_register_face():
    try:
        if face_recognition is None:
            return jsonify({
                'success': False,
                'message': 'Face recognition library is not available on the server.'
            }), 500

        data = request.get_json() or {}
        student_id = (data.get('student_id') or '').strip()
        first_name = (data.get('first_name') or '').strip()
        last_name = (data.get('last_name') or '').strip()
        course = (data.get('course') or 'BSCS').strip() or 'BSCS'
        year_section = normalize_year_section(data.get('year_section'), default_section='BSCS 4-C')
        gender = (data.get('gender') or 'Female').strip() or 'Female'
        image_data = data.get('image')
        images_list = data.get('images') if isinstance(data.get('images'), list) else []

        if not all([student_id, first_name, last_name]) or (not image_data and not images_list):
            return jsonify({
                'success': False,
                'message': 'Student ID, First Name, Last Name, and Face Image are required.'
            }), 400

        candidate_frames = images_list if images_list else [image_data]
        valid_encodings = []
        primary_img_bgr = None
        primary_measurement = None
        last_reject_reason = None

        for frame_b64 in candidate_frames:
            img_bgr = decode_base64_image(frame_b64)
            if img_bgr is None:
                last_reject_reason = 'Invalid or empty camera frame.'
                continue

            rgb_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            try:
                face_locations = face_recognition.face_locations(rgb_img, model='hog')
            except Exception:
                last_reject_reason = 'Unable to scan face on the frame. Please try again.'
                continue

            if not face_locations:
                last_reject_reason = 'No face detected in the captured frame. Face the camera directly.'
                continue

            ranked_faces = sorted(
                face_locations,
                key=lambda loc: max(0, (loc[2] - loc[0])) * max(0, (loc[1] - loc[3])),
                reverse=True
            )
            primary_face = ranked_faces[0]
            primary_area = max(1, max(0, (primary_face[2] - primary_face[0])) * max(0, (primary_face[1] - primary_face[3])))
            face_locations = [primary_face]
            valid_frame, quality_msg = assess_frame_liveness_and_quality(img_bgr, primary_face)
            if not valid_frame:
                last_reject_reason = quality_msg
                continue

            try:
                encs = face_recognition.face_encodings(rgb_img, known_face_locations=face_locations)
            except Exception:
                encs = None

            if encs and encs[0] is not None:
                valid_encodings.append(encs[0])
                if primary_img_bgr is None:
                    primary_img_bgr = img_bgr
                    primary_measurement = compute_server_face_measurement(rgb_img, face_locations[0])
            else:
                last_reject_reason = 'Unable to extract facial features. Try better lighting.'

        if primary_img_bgr is None or not valid_encodings:
            return jsonify({
                'success': False,
                'message': last_reject_reason or 'No clear single face detected. Please face the camera squarely and try again.'
            }), 400

        avg_embedding = np.mean(np.array(valid_encodings, dtype=np.float64), axis=0)
        embedding_json = json.dumps(avg_embedding.tolist())

        photo_filename = f"{student_id}.jpg"
        photo_abs_path = os.path.join(app.config['UPLOAD_FOLDER'], photo_filename)
        cv2.imwrite(photo_abs_path, primary_img_bgr)
        photo_rel_path = f"uploads/{photo_filename}"

        existing_student = Student.query.filter_by(student_id=student_id).first()
        if existing_student:
            existing_student.first_name = first_name
            existing_student.last_name = last_name
            existing_student.course = course
            existing_student.year_section = year_section
            existing_student.gender = gender
            existing_student.photo_path = photo_rel_path
            existing_student.face_embedding = embedding_json
            existing_student.is_active = True
            msg = f"Face & record updated for {first_name} {last_name} ({student_id}) in {year_section}."
        else:
            new_student = Student(
                student_id=student_id,
                first_name=first_name,
                last_name=last_name,
                course=course,
                year_section=year_section,
                gender=gender,
                photo_path=photo_rel_path,
                face_embedding=embedding_json,
                is_active=True
            )
            db.session.add(new_student)
            msg = f"Face registered successfully for {first_name} {last_name} ({student_id}) in {year_section}."

        db.session.add(AuditLog(
            user_id=current_user.id,
            action=f"Registered/updated face for Student ID {student_id} [{year_section}]"
        ))
        db.session.commit()
        return jsonify({
            'success': True,
            'message': msg,
            'year_section': year_section,
            'redirect_url': url_for('students'),
            'face_measurement': primary_measurement
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f"Registration error: {str(e)}"}), 500


@app.route('/api/mark-attendance', methods=['POST'])
@login_required
@role_required('Administrator', 'Teacher')
def api_mark_attendance():
    try:
        if face_recognition is None:
            return jsonify({
                'success': False,
                'message': 'Face recognition library is not available on the server.'
            }), 500

        data = request.get_json() or {}
        image_data = data.get('image')
        subject = normalize_scanner_subject(data.get('subject') or 'General') or 'General'
        expected_student_id = (data.get('student_id') or '').strip()
        client_measurement = data.get('face_measurement')

        if not image_data:
            return jsonify({'success': False, 'message': 'No camera image received.'}), 400

        valid_meas, meas_msg = validate_face_measurement(client_measurement)
        if not valid_meas:
            return jsonify({'success': False, 'message': meas_msg}), 200

        img_bgr = decode_base64_image(image_data)
        if img_bgr is None:
            return jsonify({'success': False, 'message': 'Invalid frame data.'}), 400

        rgb_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_img, model='hog')

        if len(face_locations) == 0:
            return jsonify({'success': False, 'message': 'No face detected in live scan.'}), 200

        ranked_faces = sorted(
            face_locations,
            key=lambda loc: max(0, (loc[2] - loc[0])) * max(0, (loc[1] - loc[3])),
            reverse=True
        )
        primary_face = ranked_faces[0]
        primary_area = max(1, max(0, (primary_face[2] - primary_face[0])) * max(0, (primary_face[1] - primary_face[3])))
        face_locations = [primary_face]
        valid_frame, quality_msg = assess_frame_liveness_and_quality(img_bgr, primary_face)
        if not valid_frame:
            return jsonify({'success': False, 'message': quality_msg}), 200

        live_encodings = face_recognition.face_encodings(rgb_img, known_face_locations=face_locations)
        if not live_encodings or live_encodings[0] is None:
            return jsonify({'success': False, 'message': 'Unable to encode face features.'}), 200

        live_enc = live_encodings[0]

        students_query = Student.query.filter(Student.is_active == True, Student.face_embedding.isnot(None))
        if expected_student_id:
            students_query = students_query.filter(Student.student_id == expected_student_id)
        enrolled_students = students_query.all()

        if not enrolled_students:
            return jsonify({'success': False, 'message': 'No enrolled face profiles found in database.'}), 200

        matched_candidates = []
        for st in enrolled_students:
            stored_enc = parse_embedding(st.face_embedding)
            if stored_enc is None:
                continue
            dist = float(np.linalg.norm(stored_enc - live_enc))
            matched_candidates.append((dist, st))

        if not matched_candidates:
            return jsonify({'success': False, 'message': 'No valid 128-d face embeddings available.'}), 200

        matched_candidates.sort(key=lambda x: x[0])
        best_dist, best_student = matched_candidates[0]

        if best_dist > FACE_MATCH_THRESHOLD:
            return jsonify({
                'success': False,
                'message': f'Face not recognized (distance={best_dist:.3f}). Please register or align face clearly.'
            }), 200

        if len(matched_candidates) > 1:
            second_dist = matched_candidates[1][0]
            if (second_dist - best_dist) < MIN_MATCH_MARGIN:
                return jsonify({
                    'success': False,
                    'message': 'Ambiguous face match between similar profiles. Please hold still and face camera directly.'
                }), 200

        ph_now = get_ph_now()
        cooldown_cutoff = ph_now - timedelta(minutes=ATTENDANCE_COOLDOWN_MINUTES)

        recent_att = Attendance.query.filter(
            Attendance.student_db_id == best_student.id,
            Attendance.subject == subject,
            Attendance.timestamp >= cooldown_cutoff
        ).order_by(Attendance.timestamp.desc()).first()

        if recent_att:
            return jsonify({
                'success': True,
                'already_marked': True,
                'status': recent_att.status,
                'student_id': best_student.student_id,
                'student_name': f"{best_student.first_name} {best_student.last_name}".strip(),
                'course_section': format_course_section(best_student.course, best_student.year_section),
                'timestamp': recent_att.timestamp.strftime('%I:%M:%S %p'),
                'message': f"Attendance already recorded ({recent_att.status}) for {best_student.first_name} {best_student.last_name}."
            }), 200

        status_val = 'Present'
        sched = ClassSchedule.query.filter(ClassSchedule.subject_name.ilike(subject)).first()
        if sched and sched.start_time:
            grace_end = (datetime.combine(ph_now.date(), sched.start_time) + timedelta(minutes=15)).time()
            if ph_now.time() > grace_end:
                status_val = 'Late'

        att_record = Attendance(
            student_db_id=best_student.id,
            timestamp=ph_now,
            status=status_val,
            method='Face Recognition',
            subject=subject
        )
        db.session.add(att_record)
        db.session.add(AuditLog(
            user_id=current_user.id,
            action=f"Marked {status_val} for {best_student.student_id} in {subject} (dist={best_dist:.3f})"
        ))
        db.session.commit()

        return jsonify({
            'success': True,
            'already_marked': False,
            'status': status_val,
            'student_id': best_student.student_id,
            'student_name': f"{best_student.first_name} {best_student.last_name}".strip(),
            'course_section': format_course_section(best_student.course, best_student.year_section),
            'timestamp': ph_now.strftime('%I:%M:%S %p'),
            'message': f"Marked {status_val} for {best_student.first_name} {best_student.last_name} ({best_student.student_id})."
        }), 200

    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f"Attendance scan error: {str(e)}"}), 500


@app.route('/students')
@login_required
def students():
    clean_non_student_records()
    all_students = Student.query.filter_by(is_active=True).order_by(Student.last_name.asc(), Student.first_name.asc()).all()
    return render_template('students.html', students=all_students)


@app.route('/api/students/<student_id>/schedule')
@login_required
def api_student_schedule(student_id):
    db_id = request.args.get('db_id', type=int)

    student = None
    if db_id:
        student = Student.query.filter_by(id=db_id, is_active=True).first()
    if not student:
        student = Student.query.filter_by(student_id=str(student_id).strip(), is_active=True).first()

    if not student:
        return jsonify({
            'student_id': str(student_id).strip(),
            'student_name': '',
            'course_section': '',
            'semester': '1st Semester',
            'year': '2026-2027',
            'schedules': []
        }), 404

    student_sec_norm = normalize_year_section(student.year_section, default_section='BSCS 4-C')
    student_year_match = re.search(r'([1-4])', student_sec_norm)
    yr_digit = student_year_match.group(1) if student_year_match else ''

    all_scheds = ClassSchedule.query.order_by(ClassSchedule.id.asc()).all()
    matched_scheds = []
    for s in all_scheds:
        s_sec_norm = normalize_year_section(s.section, default_section='')
        s_yl_lower = (s.year_level or '').lower()
        if (s_sec_norm and s_sec_norm.lower() == student_sec_norm.lower()) or (yr_digit and yr_digit in s_yl_lower):
            matched_scheds.append(s)

    attended_rows = Attendance.query.filter_by(student_db_id=student.id).all()
    attended_days_by_subj = {}
    for att in attended_rows:
        subj_key = (att.subject or '').strip().lower()
        if subj_key and subj_key != 'general':
            day_abbr = att.timestamp.astimezone(PH_TIMEZONE).strftime('%a') if att.timestamp else ''
            attended_days_by_subj.setdefault(subj_key, set())
            if day_abbr:
                attended_days_by_subj[subj_key].add(day_abbr)

    schedules_out = []
    seen_keys = set()

    for s in matched_scheds:
        subj_name = (s.subject_name or '').strip()
        if not subj_name:
            continue

        start_str = s.start_time.strftime('%I:%M %p') if s.start_time else ''
        end_str = s.end_time.strftime('%I:%M %p') if s.end_time else ''
        time_str = f"{start_str} - {end_str}".strip(' -')
        days_str = (s.schedule_days or '').strip()

        subj_key = subj_name.lower()
        if subj_key in attended_days_by_subj and attended_days_by_subj[subj_key]:
            days_display = ', '.join(sorted(attended_days_by_subj[subj_key]))
        else:
            days_display = days_str

        dedup_key = (subj_key, days_display.lower(), time_str.lower())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        schedules_out.append({
            'code': f"SUBJ-{s.id:03d}",
            'subject': subj_name,
            'time': time_str,
            'days': days_display,
            'units': 3.0
        })

    full_name = f"{student.first_name} {student.last_name}".strip()
    course_sec = format_course_section(student.course, student_sec_norm)

    return jsonify({
        'student_id': student.student_id,
        'student_name': full_name,
        'course_section': course_sec,
        'semester': '1st Semester',
        'year': '2026-2027',
        'schedules': schedules_out
    })


@app.route('/api/student/update/<int:student_id>', methods=['POST'])
@login_required
@role_required('Administrator')
def api_update_student(student_id):
    try:
        student = Student.query.get_or_404(student_id)
        data = request.get_json() or {}

        full_name = (data.get('full_name') or '').strip()
        if full_name:
            parts = full_name.split(maxsplit=1)
            student.first_name = parts[0]
            student.last_name = parts[1] if len(parts) > 1 else ''
        else:
            student.first_name = (data.get('first_name') or student.first_name).strip()
            student.last_name = (data.get('last_name') or student.last_name).strip()

        student.course = (data.get('course') or student.course).strip()
        student.year_section = normalize_year_section(data.get('year_section'), default_section=student.year_section or 'BSCS 4-C')
        student.gender = (data.get('gender') or student.gender).strip()
        student.is_active = True

        img_str = (data.get('image') or data.get('photo_base64') or '').strip()
        if img_str and face_recognition is not None:
            img_bgr = decode_base64_image(img_str)
            if img_bgr is not None:
                rgb_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                face_locations = face_recognition.face_locations(rgb_img, model='hog')
                # Piliin ang pinakamalaking mukha sa harap kapag may tao sa likod
                if face_locations:
                    primary_face = max(face_locations, key=lambda loc: max(0, loc[2] - loc[0]) * max(0, loc[1] - loc[3]))
                    face_locations = [primary_face]
                    encs = face_recognition.face_encodings(rgb_img, known_face_locations=face_locations if face_locations else None, num_jitters=2)
                if encs and encs[0] is not None:
                    photo_filename = f"{student.student_id}.jpg"
                    photo_abs_path = os.path.join(app.config['UPLOAD_FOLDER'], photo_filename)
                    cv2.imwrite(photo_abs_path, img_bgr)
                    student.photo_path = f"uploads/{photo_filename}"
                    student.face_embedding = json.dumps(encs[0].tolist())

        db.session.add(AuditLog(
            user_id=current_user.id,
            action=f"Updated student {student.student_id} ({student.year_section})"
        ))
        db.session.commit()
        return jsonify({'success': True, 'message': 'Student record updated successfully.'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/students/<int:student_id>/update', methods=['POST'])
@login_required
@role_required('Administrator')
def update_student_from_modal(student_id):
    return api_update_student(student_id)


@app.route('/students/bulk-delete', methods=['POST'])
@login_required
@role_required('Administrator')
def bulk_delete_students():
    try:
        data = request.get_json() or {}
        ids = data.get('student_ids') or []
        if not ids:
            return jsonify({'success': False, 'message': 'No students selected.'}), 400

        deleted_count = 0
        for sid in ids:
            st = Student.query.get(int(sid))
            if st:
                st.is_active = False
                deleted_count += 1

        db.session.commit()
        return jsonify({'success': True, 'message': f'Removed {deleted_count} selected student(s).'})
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/delete-student/<int:student_id>')
@login_required
@role_required('Administrator')
def delete_student(student_id):
    st = Student.query.get_or_404(student_id)
    st.is_active = False
    db.session.commit()
    flash(f"Removed {st.first_name} {st.last_name}.", "info")
    return redirect(url_for('students'))


@app.route('/attendance-scan')
@login_required
@role_required('Administrator', 'Teacher')
def attendance_scan():
    schedules = ClassSchedule.query.order_by(ClassSchedule.id.desc()).all()
    seen = set()
    subject_options = []
    for s in schedules:
        subj = (s.subject_name or '').strip()
        if subj and subj.lower() not in seen:
            seen.add(subj.lower())
            subject_options.append(s)
    return render_template('attendance_scan.html', schedules=schedules, subject_options=subject_options, schedule_map=get_subject_schedules_map())


@app.route('/schedules')
@login_required
def schedules_page():
    schedules = ClassSchedule.query.order_by(ClassSchedule.id.desc()).all()
    return render_template('schedules.html', schedules=schedules)


@app.route('/faculty')
@login_required
def faculty():
    instructors = User.query.filter_by(role='Teacher').all()
    return render_template('faculty.html', instructors=instructors)


@app.route('/reports')
@login_required
def reports():
    logs = Attendance.query.join(Student).filter(Student.is_active == True).order_by(Attendance.timestamp.desc()).all()
    grouped = {}
    for att in logs:
        if not att.student:
            continue
        sid = att.student.id
        if sid not in grouped:
            grouped[sid] = {
                'student': att.student,
                'records': [],
                'present_count': 0,
                'late_count': 0,
                'absent_count': 0,
                'month_label': att.timestamp.strftime('%B %Y') if att.timestamp else 'N/A',
                'month_name': att.timestamp.strftime('%B %Y') if att.timestamp else 'N/A',
            }
        grouped[sid]['records'].append(att)
        st = (att.status or '').strip().lower()
        if st == 'present':
            grouped[sid]['present_count'] += 1
        elif st == 'late':
            grouped[sid]['late_count'] += 1
        elif st == 'absent':
            grouped[sid]['absent_count'] += 1
    attendance_summary = list(grouped.values())
    return render_template('reports.html', logs=logs, attendance=logs, attendances=logs, attendance_summary=attendance_summary)


@app.route('/search-engine')
@login_required
def search_engine():
    q = (request.args.get('q') or '').strip()
    results = []
    if q:
        like_q = f"%{q}%"
        results = Student.query.filter(
            Student.is_active == True,
            (Student.student_id.ilike(like_q)) |
            (Student.first_name.ilike(like_q)) |
            (Student.last_name.ilike(like_q)) |
            (Student.year_section.ilike(like_q))
        ).all()
    return render_template('search_engine.html', query=q, results=results)


@app.route('/api/schedule/add', methods=['POST'])
def api_add_schedule():
    try:
        from datetime import datetime, time
        data = request.get_json(silent=True) or request.form.to_dict() or {}
        subject_name = (data.get('subject_name') or data.get('subject') or '').strip()
        if not subject_name:
            return jsonify({'success': False, 'error': 'Subject name is required.'}), 400

        year_level = (data.get('year_level') or 'BSCS 1st Year').strip()
        section = (data.get('section') or 'BSCS 1-A').strip()
        course = (data.get('course') or 'BSCS').strip()
        schedule_days = (data.get('schedule_days') or data.get('days') or 'MWF').strip()
        teacher_name = (data.get('teacher_name') or data.get('teacher') or 'TBA').strip()

        def parse_time_val(val, fallback):
            if not val:
                return fallback
            s = str(val).strip()
            for fmt in ('%H:%M:%S', '%H:%M', '%I:%M %p', '%I:%M%p'):
                try:
                    return datetime.strptime(s, fmt).time()
                except ValueError:
                    continue
            return fallback

        start_t = parse_time_val(data.get('start_time'), time(7, 30))
        end_t = parse_time_val(data.get('end_time'), time(17, 0))

        sched = ClassSchedule(
            subject_name=subject_name,
            year_level=year_level,
            section=section,
            course=course,
            schedule_days=schedule_days,
            start_time=start_t,
            end_time=end_t,
            teacher_name=teacher_name,
        )
        db.session.add(sched)
        db.session.commit()
        return jsonify({'success': True, 'id': sched.id, 'message': 'Schedule saved.'}), 201
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/schedule/delete/<int:schedule_id>', methods=['POST','DELETE'])
def api_delete_schedule(schedule_id):
    try:
        sched = ClassSchedule.query.get(schedule_id)
        if not sched:
            return jsonify({'success': False, 'error': 'Schedule not found.'}), 404
        db.session.delete(sched)
        db.session.commit()
        return jsonify({'success': True, 'message': 'Schedule deleted.'}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'error': str(e)}), 500

with app.app_context():
    db.create_all()
    ensure_schema_columns()
    clean_non_student_records()
    admin_user = User.query.filter_by(username='admin').first()
    if not admin_user:
        admin_user = User(
            username='admin',
            email='admin@cetc.local',
            password=bcrypt.generate_password_hash('Admin@123').decode('utf-8'),
            role='Administrator',
            full_name='CETC System Administrator'
        )
        db.session.add(admin_user)
        db.session.commit()
    elif not admin_user.email:
        admin_user.email = 'admin@cetc.local'
        db.session.commit()




@app.route('/api/student/<student_id>/attendance-summary')
@login_required
def api_student_attendance_summary(student_id):
    student = Student.query.filter_by(student_id=str(student_id).strip()).first()
    if not student:
        return jsonify({'ok': False, 'error': 'Student not found'}), 404

    rows = Attendance.query.filter_by(student_db_id=student.id).order_by(Attendance.timestamp.desc()).all()
    now = datetime.now()
    week_cutoff = now - timedelta(days=7)
    month_cutoff = now - timedelta(days=30)

    def tally(items):
        present = sum(1 for r in items if (r.status or '').strip().lower() == 'present')
        late = sum(1 for r in items if (r.status or '').strip().lower() == 'late')
        absent = sum(1 for r in items if (r.status or '').strip().lower() == 'absent')
        return {'present': present, 'late': late, 'absent': absent, 'total': len(items)}

    weekly_rows = [r for r in rows if r.timestamp and r.timestamp >= week_cutoff]
    monthly_rows = [r for r in rows if r.timestamp and r.timestamp >= month_cutoff]

    return jsonify({
        'ok': True,
        'student_id': student.student_id,
        'full_name': f"{student.first_name or ''} {student.last_name or ''}".strip(),
        'course_section': f"{student.course or ''} {student.year_section or ''}".strip(),
        'weekly': tally(weekly_rows),
        'monthly': tally(monthly_rows),
        'latest_date': rows[0].timestamp.strftime('%Y-%m-%d') if rows and rows[0].timestamp else None,
        'latest_time': rows[0].timestamp.strftime('%I:%M %p') if rows and rows[0].timestamp else None,
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
