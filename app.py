from flask import Flask, render_template, request, redirect, url_for
from attendance import (
    register_student,
    run_attendance,
    view_attendance,
    load_students,
    delete_student
)
import os
import csv
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).parent
ATTENDANCE_DIR = BASE_DIR / "attendance_records"


@app.route("/")
def home():
    students = load_students()
    total_students = len(students)

    return render_template(
        "index.html",
        total_students=total_students
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        sid = request.form["student_id"]
        name = request.form["student_name"]

        register_student(sid, name)

        return redirect(url_for("students"))

    return render_template("register.html")


@app.route("/attendance")
def attendance():
    run_attendance()
    return redirect(url_for("records"))


@app.route("/students")
def students():
    data = load_students()
    return render_template("students.html", students=data)


@app.route("/delete/<student_id>")
def delete(student_id):
    delete_student(student_id)
    return redirect(url_for("students"))


@app.route("/records")
def records():
    records_data = []

    files = sorted(os.listdir(ATTENDANCE_DIR), reverse=True)

    if files:
        latest_file = ATTENDANCE_DIR / files[0]

        with open(latest_file, "r") as f:
            reader = csv.reader(f)

            for row in reader:
                records_data.append(row)

    return render_template(
        "records.html",
        records=records_data
    )
@app.route("/search", methods=["GET", "POST"])
def search():

    result = None

    if request.method == "POST":

        student_name = request.form.get("student_name")
        selected_date = request.form.get("date")

        filename = ATTENDANCE_DIR / f"attendance_{selected_date}.csv"

        found = False

        if filename.exists():

            with open(filename, "r") as f:

                reader = csv.reader(f)

                for row in reader:

                    if len(row) >= 3:

                        csv_name = row[0].strip().lower()
                        search_name = student_name.strip().lower()

                        if csv_name == search_name:

                            result = {
                                "name": row[0],
                                "time": row[1],
                                "status": "PRESENT",
                                "date": selected_date
                            }

                            found = True
                            break

        if not found:

            result = {
                "name": student_name,
                "date": selected_date,
                "status": "ABSENT",
                "time": "-"
            }

    return render_template(
        "search.html",
        result=result
    )

if __name__ == "__main__":
    app.run(debug=True)