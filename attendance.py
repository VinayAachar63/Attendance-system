

import cv2
import csv
import json
import pickle
import numpy as np
from datetime import datetime, date
from pathlib import Path
import os


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
FACES_DIR      = BASE_DIR / "registered_faces"
MODEL_FILE     = BASE_DIR / "lbph_model.yml"
LABEL_MAP_FILE = BASE_DIR / "label_map.pkl"   # int label ↔ name
ATTENDANCE_DIR = BASE_DIR / "attendance_records"
STUDENTS_FILE  = BASE_DIR / "students.json"

for d in [FACES_DIR, ATTENDANCE_DIR]:
    d.mkdir(exist_ok=True)


# ── LBPH threshold — LOWER = stricter (harder to match) ──────────────────────
# 0–50   : very strict  (may miss tilted faces)
# 51–75  : recommended  (good balance)
# 76–100 : lenient      (more false positives)
LBPH_THRESHOLD = 70


# ── Cascade detector ──────────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ─────────────────────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_students() -> dict:
    return json.loads(STUDENTS_FILE.read_text()) if STUDENTS_FILE.exists() else {}

def save_students(s: dict):
    STUDENTS_FILE.write_text(json.dumps(s, indent=2))

def load_label_map() -> dict:          # { int_label : name }
    if LABEL_MAP_FILE.exists():
        with open(LABEL_MAP_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_label_map(m: dict):
    with open(LABEL_MAP_FILE, "wb") as f:
        pickle.dump(m, f)

def load_model():
    """Return a trained LBPHFaceRecognizer or None."""
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if MODEL_FILE.exists():
        recognizer.read(str(MODEL_FILE))
        return recognizer
    return None

def save_model(recognizer):
    recognizer.save(str(MODEL_FILE))


# ─────────────────────────────────────────────────────────────────────────────
# Face detection / preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def detect_faces(gray):
    return face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80)
    )

def preprocess(gray_face, size=(100, 100)):
    """Resize + histogram-equalise for consistent lighting."""
    resized = cv2.resize(gray_face, size)
    return cv2.equalizeHist(resized)


# ─────────────────────────────────────────────────────────────────────────────
# Attendance CSV helpers
# ─────────────────────────────────────────────────────────────────────────────
def today_csv() -> Path:
    return ATTENDANCE_DIR / f"attendance_{date.today()}.csv"

def load_todays_attendance() -> set:
    p = today_csv()
    if not p.exists():
        return set()
    with open(p) as f:
        return {r[0] for r in csv.reader(f) if r}

def mark_attendance(name: str) -> bool:
    """Write a row only if not already marked today. Returns True if newly marked."""
    if name in load_todays_attendance():
        return False
    with open(today_csv(), "a", newline="") as f:
        csv.writer(f).writerow(
            [name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Present"]
        )
    return True


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 1 – Register a new student
# ─────────────────────────────────────────────────────────────────────────────
def register_student(student_id: str, name: str, n_samples: int = 60):
    """
    Collect face samples → retrain LBPH model with ALL registered students.
    Retraining ensures the model stays consistent even after multiple registrations.
    """
    students  = load_students()
    label_map = load_label_map()

    # Assign a unique integer label for this student
    if student_id in students:
        label = students[student_id]["label"]
        print(f"  ℹ️  Re-registering existing student '{name}' (updating samples)")
    else:
        label = max(label_map.keys(), default=-1) + 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌  Cannot open camera.")
        return False

    print(f"\n📷  Look at the camera. Collecting {n_samples} samples for '{name}' …")
    print("     TIP: Slightly move your head (left/right/up/down) for variety.\n")

    face_dir = FACES_DIR / student_id
    face_dir.mkdir(exist_ok=True)
    collected = 0

    while collected < n_samples:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        display = frame.copy()
        for (x, y, w, h) in faces[:1]:
            face_roi = preprocess(gray[y:y+h, x:x+w])
            img_path = str(face_dir / f"{collected:04d}.jpg")
            cv2.imwrite(img_path, face_roi)
            collected += 1

            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 220, 100), 2)
            cv2.putText(display, f"Captured {collected}/{n_samples}",
                        (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 100), 2)

        bar_w = int((collected / n_samples) * (frame.shape[1] - 20))
        cv2.rectangle(display, (10, frame.shape[0]-20), (frame.shape[1]-10, frame.shape[0]-8), (60,60,60), -1)
        cv2.rectangle(display, (10, frame.shape[0]-20), (10 + bar_w,        frame.shape[0]-8), (0,220,100), -1)
        cv2.putText(display, f"Registering: {name}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 0), 2)
        cv2.imshow("Register Student  —  press Q to cancel", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    saved = list(face_dir.glob("*.jpg"))
    if len(saved) < 10:
        print("❌  Too few samples. Try again with better lighting.")
        return False

    # ── Retrain LBPH on ALL registered faces ──────────────────────────────
    print(f"\n  🔄  Training model with all registered students …")
    label_map[label] = name
    students[student_id] = {"name": name, "label": label,
                             "registered_at": str(datetime.now())}
    save_label_map(label_map)
    save_students(students)

    all_faces, all_labels = [], []
    for sid, info in students.items():
        lbl = info["label"]
        d   = FACES_DIR / sid
        for img_path in d.glob("*.jpg"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                all_faces.append(img)
                all_labels.append(lbl)

    if not all_faces:
        print("❌  No face images found to train on.")
        return False

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(all_faces, np.array(all_labels))
    save_model(recognizer)

    print(f"  ✅  '{name}' registered! Model trained on {len(all_faces)} images "
          f"across {len(students)} student(s).")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 2 – Run live attendance session
# ─────────────────────────────────────────────────────────────────────────────
def run_attendance(duration_minutes: int = 0):
    recognizer = load_model()
    label_map  = load_label_map()

    if recognizer is None or not label_map:
        print("⚠️   No trained model found. Register at least one student first.")
        return

    marked_today  = load_todays_attendance()
    newly_marked  = set()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌  Cannot open camera.")
        return

    print("\n🎓  Attendance session started.  Press 'q' to stop.\n")
    start = datetime.now()

    # Smoothing: track last N predictions per face region to reduce flicker
    SMOOTH_N   = 5
    pred_buffer: list[tuple[str, float]] = []   # rolling window

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        for (x, y, w, h) in faces:
            face_roi = preprocess(gray[y:y+h, x:x+w])

            # ── LBPH prediction ─────────────────────────────────────────────
            raw_label, confidence = recognizer.predict(face_roi)
            # confidence: 0 = perfect match, higher = worse match
            # We accept only if confidence < LBPH_THRESHOLD
            if confidence < LBPH_THRESHOLD:
                name = label_map.get(raw_label, "Unknown")
            else:
                name = "Unknown"

            # ── Smoothing over last SMOOTH_N frames ─────────────────────────
            pred_buffer.append((name, confidence))
            if len(pred_buffer) > SMOOTH_N:
                pred_buffer.pop(0)

            # Vote: pick most frequent name in buffer
            from collections import Counter
            vote_name = Counter(n for n, _ in pred_buffer).most_common(1)[0][0]
            avg_conf  = np.mean([c for n, c in pred_buffer if n == vote_name])

            # ── Draw bounding box & label ───────────────────────────────────
            if vote_name != "Unknown":
                if vote_name not in marked_today:
                    # GREEN → newly recognised, mark attendance
                    color   = (0, 210, 80)
                    status  = "PRESENT"
                    new = mark_attendance(vote_name)
                    if new:
                        marked_today.add(vote_name)
                        newly_marked.add(vote_name)
                        print(f"  ✅  MARKED: {vote_name}  (confidence score: {confidence:.1f})")
                else:
                    # YELLOW → already marked today
                    color  = (0, 200, 220)
                    status = "ALREADY MARKED"

                label_text = f"{vote_name} | {status}"
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
                cv2.putText(frame, label_text, (x+4, y-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            else:
                # RED → unknown person, NO attendance
                color = (0, 0, 220)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                cv2.rectangle(frame, (x, y-36), (x+w, y), color, -1)
                cv2.putText(frame, "UNKNOWN PERSON", (x+4, y-18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(frame, "NOT REGISTERED", (x+4, y-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                # Flashing border effect for unknown
                if (datetime.now().microsecond // 250000) % 2 == 0:
                    cv2.rectangle(frame, (x-3, y-3), (x+w+3, y+h+3), (0, 0, 255), 2)

        # ── HUD overlay ─────────────────────────────────────────────────────
        h_frame = frame.shape[0]
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (20, 20, 20), -1)
        cv2.putText(frame, f"  AI Attendance  |  {date.today()}  |  Present today: {len(marked_today)}",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 50), 2)
        cv2.putText(frame, "Q = quit",
                    (frame.shape[1] - 90, h_frame - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

        cv2.imshow("AI Smart Attendance System  v2.0", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if duration_minutes:
            elapsed = (datetime.now() - start).seconds // 60
            if elapsed >= duration_minutes:
                print(f"⏱  Session ended after {duration_minutes} min.")
                break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'─'*50}")
    print(f"  📋  Session complete")
    print(f"  Newly marked  : {len(newly_marked)} — {sorted(newly_marked) or 'none'}")
    print(f"  Total present : {len(marked_today)}")
    print(f"  CSV saved to  : {today_csv()}")
    print(f"{'─'*50}\n")


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 3 – View attendance
# ─────────────────────────────────────────────────────────────────────────────
def view_attendance(target_date: str = None):
    path = ATTENDANCE_DIR / f"attendance_{target_date}.csv" if target_date else today_csv()
    if not path.exists():
        print(f"\n  📭  No record for {target_date or date.today()}.\n")
        return
    print(f"\n{'─'*56}")
    print(f"  📅  {path.stem.replace('attendance_', 'Attendance — ')}")
    print(f"{'─'*56}")
    print(f"  {'Name':<22} {'Time':<22} Status")
    print(f"{'─'*56}")
    rows = [r for r in csv.reader(open(path)) if r]
    for r in rows:
        print(f"  {r[0]:<22} {r[1]:<22} {r[2]}")
    print(f"{'─'*56}")
    print(f"  Total present: {len(rows)}\n")


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 4 – List registered students
# ─────────────────────────────────────────────────────────────────────────────
def list_students():
    students = load_students()
    if not students:
        print("\n  📭  No students registered yet.\n")
        return
    print(f"\n{'─'*50}")
    print(f"  {'ID':<12} {'Name':<22} {'Label':<8} Registered")
    print(f"{'─'*50}")
    for sid, info in students.items():
        print(f"  {sid:<12} {info['name']:<22} {info['label']:<8} {info.get('registered_at','')[:10]}")
    print(f"{'─'*50}")
    print(f"  Total: {len(students)} student(s)\n")


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE 5 – Delete a student
# ─────────────────────────────────────────────────────────────────────────────
def delete_student(student_id: str):
    students  = load_students()
    label_map = load_label_map()
    if student_id not in students:
        print(f"  ⚠️  Student ID '{student_id}' not found.")
        return

    name  = students[student_id]["name"]
    label = students[student_id]["label"]

    # Remove face images
    import shutil
    face_dir = FACES_DIR / student_id
    if face_dir.exists():
        shutil.rmtree(face_dir)

    del students[student_id]
    del label_map[label]
    save_students(students)
    save_label_map(label_map)

    # Retrain without this student
    if students:
        print(f"  🔄  Retraining model without '{name}' …")
        all_faces, all_labels = [], []
        for sid, info in students.items():
            for img_path in (FACES_DIR / sid).glob("*.jpg"):
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    all_faces.append(img)
                    all_labels.append(info["label"])
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(all_faces, np.array(all_labels))
        save_model(recognizer)
    else:
        if MODEL_FILE.exists():
            MODEL_FILE.unlink()
        print("  ℹ️  No students left — model cleared.")

    print(f"  ✅  '{name}' removed successfully.\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI Menu
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "═"*52)
    print("  🎓  AI Smart Attendance System  v2.0")
    print("  Powered by OpenCV LBPH Face Recognizer")
    print("═"*52)

    while True:
        print("\n  1.  Register new student")
        print("  2.  Start attendance session")
        print("  3.  View today's attendance")
        print("  4.  List registered students")
        print("  5.  View attendance for a specific date")
        print("  6.  Delete a student")
        print("  0.  Exit")
        choice = input("\n  Choice: ").strip()

        if choice == "1":
            sid  = input("  Student ID   : ").strip()
            name = input("  Student Name : ").strip()
            if sid and name:
                register_student(sid, name)
            else:
                print("  ⚠️  ID and Name cannot be empty.")

        elif choice == "2":
            run_attendance()

        elif choice == "3":
            view_attendance()

        elif choice == "4":
            list_students()

        elif choice == "5":
            d = input("  Date (YYYY-MM-DD): ").strip()
            view_attendance(d)

        elif choice == "6":
            list_students()
            sid = input("  Enter Student ID to delete: ").strip()
            confirm = input(f"  Delete '{sid}'? (yes/no): ").strip().lower()
            if confirm == "yes":
                delete_student(sid)

        elif choice == "0":
            print("\n  👋  Goodbye!\n")
            break
        else:
            print("  ⚠️  Invalid choice.")


if __name__ == "__main__":
    main()
