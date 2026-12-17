"""Shared logic for the attendance system: model, recognition and CSV log."""

import multiprocessing
import os
import pickle
import warnings
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import face_recognition
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Dataset")
ENCODINGS_PATH = os.path.join(BASE_DIR, "face_encodings.pkl")
ATTENDANCE_PATH = os.path.join(BASE_DIR, "Attendance.csv")

COLUMNS = ["Name", "Date", "Time", "Status"]
UNKNOWN = "Unknown"

# Lower = stricter. The library default (0.6) is too loose for this dataset:
# photos of different people in it are as close as 0.54.
TOLERANCE = 0.5

# A person must be recognised in this many checks in a row before being marked,
# so that one wrong frame cannot create an attendance record.
CONFIRM_CHECKS = 3

# Frames wider than this are shrunk before recognition. Smaller is faster, but
# faces far from the camera are then missed.
RECOGNITION_WIDTH = 640


def load_model(path=ENCODINGS_PATH):
    """Return (encodings, names). Raises FileNotFoundError if not trained yet."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    return list(data["encodings"]), list(data["names"])


def open_camera(index=0):
    return cv2.VideoCapture(index, cv2.CAP_DSHOW)


class FaceRecognizer:
    def __init__(self, encodings, names):
        self.encodings = encodings
        self.names = names
        self._streaks = {}

    def recognize(self, frame):
        """Return [(name, (top, right, bottom, left)), ...] for a BGR frame."""
        scale = min(1.0, RECOGNITION_WIDTH / frame.shape[1])
        small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        results = []
        for encoding, loc in zip(
            face_recognition.face_encodings(rgb, locations), locations
        ):
            name = UNKNOWN
            distances = face_recognition.face_distance(self.encodings, encoding)
            if len(distances) > 0:
                best = distances.argmin()
                if distances[best] <= TOLERANCE:
                    name = self.names[best]
            results.append((name, tuple(int(v / scale) for v in loc)))
        return results

    def confirmed(self, results):
        """Names recognised in CONFIRM_CHECKS consecutive calls."""
        seen = {name for name, _ in results if name != UNKNOWN}
        self._streaks = {n: self._streaks.get(n, 0) + 1 for n in seen}
        return [n for n, count in self._streaks.items() if count >= CONFIRM_CHECKS]


def _worker(conn, encodings, names):
    recognizer = FaceRecognizer(encodings, names)
    conn.send(([], []))  # tells the app that the worker is ready
    try:
        while True:
            results = recognizer.recognize(conn.recv())
            conn.send((results, recognizer.confirmed(results)))
    except (EOFError, OSError):
        pass  # the app was closed


class BackgroundRecognizer:
    """Runs FaceRecognizer in its own process.

    Recognising one frame takes about a second on a normal CPU, which would
    freeze the video if it ran in the same process.
    """

    def __init__(self, encodings, names):
        self.names = names
        self._conn, child = multiprocessing.Pipe()
        self._process = multiprocessing.Process(
            target=_worker, args=(child, encodings, names), daemon=True)
        self._process.start()
        child.close()
        self._busy = True  # until the worker reports that it is ready

    def update(self, frame):
        """Offer the newest frame. Returns (results, confirmed_names) when a
        check has finished, else None. Raises RuntimeError if the worker died."""
        if not self._process.is_alive():
            raise RuntimeError("Face recognition stopped unexpectedly")
        try:
            finished = self._conn.recv() if self._conn.poll() else None
            if finished is not None:
                self._busy = False
            if not self._busy:
                self._conn.send(frame)
                self._busy = True
            return finished
        except (EOFError, OSError) as e:
            raise RuntimeError("Face recognition stopped unexpectedly") from e

    def close(self):
        self._conn.close()
        self._process.terminate()


def draw_results(frame, results):
    for name, (top, right, bottom, left) in results:
        color = (0, 0, 255) if name == UNKNOWN else (0, 180, 0)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom), (right, bottom + 30), color, cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


class AttendanceLog:
    """One record per person per day, stored in a CSV file."""

    def __init__(self, path=ATTENDANCE_PATH):
        self.path = path
        self._marked = set()

    def _read(self):
        if not os.path.isfile(self.path) or os.path.getsize(self.path) == 0:
            return pd.DataFrame(columns=COLUMNS)
        df = pd.read_csv(self.path, dtype=str)
        if "Status" not in df.columns:  # file written by the older version
            df["Status"] = "Present"
        return df

    def today(self):
        """Today's records as [(name, time), ...]."""
        df = self._read()
        df = df[df["Date"] == str(datetime.now().date())]
        return list(zip(df["Name"], df["Time"]))

    def mark(self, name):
        """Mark name present. Returns the time if newly marked, else None.

        Raises PermissionError if the CSV is locked (usually open in Excel);
        nothing is recorded then, so calling again later retries.
        """
        now = datetime.now()
        date = str(now.date())
        if (name, date) in self._marked:
            return None
        df = self._read()
        already = ((df["Name"] == name) & (df["Date"] == date)).any()
        if not already:
            time = now.strftime("%H:%M:%S")
            row = pd.DataFrame([[name, date, time, "Present"]], columns=COLUMNS)
            pd.concat([df, row], ignore_index=True).to_csv(self.path, index=False)
        self._marked.add((name, date))
        return None if already else time
