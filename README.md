# Auto Face Attendance System

A Windows desktop application that recognises faces from a live webcam feed and records attendance automatically.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14-5C3EE8?logo=opencv&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6)

## Screenshots

**Attendance confirmed:** a recognised person is marked present and added to today's log.

![Application window showing a recognised person and the attendance confirmed card](screenshots/attendance-confirmed.png)

**Unknown face:** a person who is not in the model is outlined in red and not recorded.

![Application window showing one recognised person and one unknown person outlined in red](screenshots/unknown-face.png)

*Screenshots show the application interface with illustrated faces and sample data to protect privacy.*

## Features

- **Automatic marking:** each person is marked present once per day, with the date and time.
- **Fewer false records:** a person must be recognised in three consecutive checks before being marked.
- **Smooth video:** recognition runs in a separate process, so the camera view does not freeze.
- **Desktop interface:** live video, today's attendance log, a confirmation card and a camera switch button.
- **Unknown faces:** people who are not in the model are outlined in red and never recorded.
- **Simple storage:** records are saved to a CSV file that opens in Excel.

## Requirements

- Windows, 64-bit
- [Python 3.11](https://www.python.org/downloads/) with the `py` launcher
- A webcam
- An internet connection for the first setup

## Getting started

### 1. Download the project

```powershell
git clone https://github.com/Haider-Ali-786/Auto-Face-Attendance-System.git
cd Auto-Face-Attendance-System
```

### 2. Install the dependencies

Double-click `setup.bat`, or run:

```powershell
.\setup.bat
```

This creates a virtual environment in `.venv` and installs everything into it. No C++ compiler is needed.

### 3. Add photos

Create a `Dataset` folder with one subfolder per person. The folder name is the name that appears in the attendance log.

```text
Dataset/
├── Person One/
│   ├── 1.jpg
│   └── 2.jpg
└── Person Two/
    ├── 1.jpg
    └── 2.jpg
```

Use several clear photos of each person. Each photo must contain exactly one face; others are skipped with a warning. Supported formats are JPG, JPEG, PNG, BMP and TIFF.

### 4. Train the model

```powershell
.\train.bat
```

Run this again whenever you add or change photos.

### 5. Start the application

```powershell
.\run.bat
```

## Other commands

| Command | Purpose |
|---|---|
| `.venv\Scripts\python main.py` | Simple webcam window without the full interface. Press `q` to quit. |
| `.venv\Scripts\python main.py --camera 1` | The same, using another camera. |
| `.venv\Scripts\python train.py --prune` | Retrain and remove people who no longer have a `Dataset` folder. |

Without `--prune`, people already in the model are kept even if their folder has been deleted.

## How it works

1. `train.py` finds the face in each photo and saves its encoding to `face_encodings.pkl`.
2. The application reads frames from the webcam and compares each detected face with the saved encodings.
3. The closest match is accepted only if it is within the configured tolerance.
4. After three consecutive matches, the person is added to `Attendance.csv`.

Example record:

```csv
Name,Date,Time,Status
Person One,2026-01-15,09:02:11,Present
```

## Configuration

These settings are at the top of `attendance_core.py`:

| Setting | Default | Effect |
|---|---|---|
| `TOLERANCE` | `0.5` | Lower values make matching stricter. |
| `CONFIRM_CHECKS` | `3` | Consecutive matches needed before marking. |
| `RECOGNITION_WIDTH` | `640` | Smaller is faster, but may miss distant faces. |

## Project structure

```text
├── gui_app.py            Desktop application
├── main.py               Simple webcam version
├── train.py              Builds the face model from photos
├── attendance_core.py    Recognition, camera and attendance logic
├── requirements.txt      Python dependencies
├── screenshots/          Images used in this README
├── setup.bat             Installs the project
├── train.bat             Trains the model
└── run.bat               Starts the desktop application
```

## Troubleshooting

| Problem | Solution |
|---|---|
| "No face model found" | Add photos to `Dataset`, then run `train.bat`. |
| "Attendance.csv is locked" | Close the file in Excel. The application retries automatically. |
| No picture from the camera | Close other apps using the camera, or press **Switch camera**. |
| Someone is shown as "Unknown" | Add more clear photos of that person and train again. |
| Setup fails | Check that 64-bit Python 3.11 is installed and you are online. |

## Privacy and limitations

- Photos, face encodings and attendance records stay on your computer. `.gitignore` excludes them from the repository.
- Face data is sensitive. Get each person's consent before adding their photos.
- There is no liveness detection, so a printed photo or a screen may be accepted as a real person. Do not use this as the only check where security matters.

## Built with

[face_recognition](https://github.com/ageitgey/face_recognition) and dlib, [OpenCV](https://opencv.org/), [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) and [pandas](https://pandas.pydata.org/).

## Author

**Haider Ali**: [@Haider-Ali-786](https://github.com/Haider-Ali-786)

## Contributors

- **Dilawar Abbas**
