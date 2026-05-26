# 🎓 AI Smart Attendance System

An AI-powered attendance system using **real-time face recognition** via your webcam. No cloud API needed — runs fully offline using OpenCV.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the system
```bash
python attendance.py
```

---

## 📋 Features

| Feature | Description |
|--------|-------------|
| 👤 Register Student | Capture 30 face samples via webcam & save encoding |
| 📷 Live Attendance | Real-time face recognition marks attendance automatically |
| 📊 View Attendance | Print today's or any date's attendance log |
| 🗂️ Student List | See all registered students |

---

## 📂 File Structure

```
attendance_system/
├── attendance.py           # Main application
├── requirements.txt        # Python dependencies
├── students.json           # Registered student records
├── face_encodings.pkl      # Saved face encodings (binary)
├── registered_faces/       # (optional) face image storage
└── attendance_records/
    ├── attendance_2025-01-15.csv
    ├── attendance_2025-01-16.csv
    └── ...
```

---

## 🧠 How It Works

1. **Registration**: Captures 30 frames of a student's face, extracts a normalized pixel-vector encoding from each, and stores the **average encoding**.
2. **Recognition**: For each detected face in live video, computes **cosine similarity** against all stored encodings. If similarity ≥ 92%, the student is identified.
3. **Attendance logging**: First match per day is written to a CSV with name, timestamp, and status.

---

## 📈 Upgrading Accuracy (Optional)

For production use, swap the lightweight OpenCV encoding with **deep face embeddings**:

```bash
pip install face-recognition  # uses dlib under the hood
```

Then replace `extract_face_encoding()` with `face_recognition.face_encodings()` and use Euclidean distance with a threshold of `0.6`.

---

## ⚙️ Configuration

Edit constants at the top of `attendance.py`:

```python
n_samples = 30        # samples captured during registration
threshold = 0.92      # cosine similarity cutoff for recognition
```

---

## 💡 Tips

- **Good lighting** significantly improves accuracy
- Register students from **multiple angles** (tilt head slightly between samples)
- Minimum camera resolution: **640×480**
