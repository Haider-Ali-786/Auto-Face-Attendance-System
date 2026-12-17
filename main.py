"""Simple webcam version. Press 'q' to quit. Usage: python main.py [--camera 1]"""

import argparse
import sys

import cv2

from attendance_core import (AttendanceLog, BackgroundRecognizer, draw_results,
                             load_model, open_camera)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="camera number (0, 1, ...)")
    args = parser.parse_args()

    try:
        encodings, names = load_model()
    except FileNotFoundError:
        sys.exit("Error: face_encodings.pkl not found. Run train.py first.")
    log = AttendanceLog()

    cam = open_camera(args.camera)
    if not cam.isOpened():
        sys.exit(f"Error: could not open camera {args.camera}.")
    recognizer = BackgroundRecognizer(encodings, names)
    results = []
    print("Camera started... Press 'q' to quit.")

    csv_locked = False
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("Failed to grab frame.")
                break
            finished = recognizer.update(frame)
            confirmed = []
            if finished:
                results, confirmed = finished
            for name in confirmed:
                try:
                    if log.mark(name):
                        print(f"Attendance marked: {name}")
                    csv_locked = False
                except PermissionError:
                    if not csv_locked:
                        print("Attendance.csv is locked. Close it in Excel; will retry.")
                    csv_locked = True
            draw_results(frame, results)
            cv2.imshow("Face Recognition Attendance System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        recognizer.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
