"""Desktop attendance app: live camera, automatic marking, today's log."""

from datetime import datetime

import customtkinter as ctk
import cv2
from PIL import Image

from attendance_core import (AttendanceLog, BackgroundRecognizer, draw_results,
                             load_model, open_camera)

ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue") 

CONFIRM_CARD_MS = 3000     # how long the "attendance confirmed" card stays visible
CAMERA_COUNT = 3           # camera numbers tried by the "Switch camera"  button


class AttendanceApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognition Attendance System")
        self.geometry("1200x650")
        self.resizable(False, False)

        self.log = AttendanceLog()
        self.recognizer = None
        self.results = []
        self.hide_card_job = None
        self.cap = None
        self.camera_index = 0

        self.build_ui()
        self.load_model()
        self.load_today()
        self.start_camera(0)

        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.update_clock()
        self.update_frame()

    def build_ui(self):
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left: video
        self.video_frame = ctk.CTkFrame(self, corner_radius=15)
        self.video_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        # customtkinter cannot go back to "no image", so use a 1-pixel one
        self.blank_image = ctk.CTkImage(Image.new("RGBA", (1, 1)), size=(1, 1))
        self.video_label = ctk.CTkLabel(self.video_frame, text="")
        self.video_label.pack(expand=True, fill="both", padx=10, pady=10)

        # Confirmation card, shown only right after someone is marked
        self.confirm_frame = ctk.CTkFrame(self.video_frame, corner_radius=15)
        ctk.CTkLabel(self.confirm_frame, text="ATTENDANCE CONFIRMED",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(padx=20, pady=(10, 5))
        self.confirm_name = ctk.CTkLabel(self.confirm_frame, text="",
                                         font=ctk.CTkFont(size=16))
        self.confirm_name.pack(pady=(0, 10))

        # Right: sidebar
        self.sidebar = ctk.CTkFrame(self, width=350, corner_radius=15)
        self.sidebar.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=20)
        ctk.CTkLabel(self.sidebar, text="Attendance Log",
                     font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(20, 10))
        self.status_label = ctk.CTkLabel(self.sidebar, text="", wraplength=300,
                                         font=ctk.CTkFont(size=14))
        self.status_label.pack(pady=(0, 15))
        self.entries = ctk.CTkScrollableFrame(self.sidebar, label_text="Today")
        self.entries.pack(fill="both", expand=True, padx=10, pady=10)
        self.time_label = ctk.CTkLabel(self.sidebar, text="",
                                       font=ctk.CTkFont(size=20, weight="bold"))
        self.time_label.pack(pady=10)
        ctk.CTkButton(self.sidebar, text="Switch camera",
                      command=self.switch_camera).pack(padx=10, fill="x")
        ctk.CTkButton(self.sidebar, text="EXIT", fg_color="#FF5C5C",
                      hover_color="#FF0000",
                      command=self.on_closing).pack(pady=20, padx=10, fill="x")

    def set_status(self, text, color="green"):
        self.status_label.configure(text=text, text_color=color)

    def show_ready(self):
        self.set_status(f"System ready - {len(set(self.recognizer.names))} people loaded")

    def load_model(self):
        try:
            self.recognizer = BackgroundRecognizer(*load_model())
            self.show_ready()
        except FileNotFoundError:
            self.set_status("No face model found. Run train.bat first.", "red")

    # Camera
    def start_camera(self, index):
        if self.cap is not None:
            self.cap.release()
        self.cap = open_camera(index)
        self.camera_index = index
        self.results = []
        return self.cap.isOpened()

    def switch_camera(self):
        for step in range(1, CAMERA_COUNT + 1):
            if self.start_camera((self.camera_index + 1) % CAMERA_COUNT):
                return

    # Attendance
    def load_today(self):
        self.shown_date = datetime.now().date()
        for widget in self.entries.winfo_children():
            widget.destroy()
        for name, time in self.log.today():
            self.add_entry(name, time)

    def add_entry(self, name, time):
        ctk.CTkLabel(self.entries, text=f"{name} - {time}  Present", anchor="w",
                     fg_color="#D4F5D4", corner_radius=5).pack(fill="x", pady=2, padx=5)

    def mark(self, name):
        try:
            time = self.log.mark(name)
        except PermissionError:
            self.set_status("Attendance.csv is locked. Close it in Excel; will retry.", "red")
            return
        if time:
            self.show_ready()
            self.add_entry(name, time)
            self.show_card(f"{name}, {time}")

    def show_card(self, text):
        self.confirm_name.configure(text=text)
        self.confirm_frame.place(relx=0.5, rely=0.03, anchor="n")
        if self.hide_card_job:
            self.after_cancel(self.hide_card_job)
        self.hide_card_job = self.after(CONFIRM_CARD_MS, self.confirm_frame.place_forget)

    def recognize(self, frame):
        if not self.recognizer:
            return
        try:
            finished = self.recognizer.update(frame)
        except RuntimeError as e:
            self.recognizer = None
            self.results = []
            self.set_status(f"{e}. Please restart the app.", "red")
            return
        if finished:
            self.results, confirmed = finished
            for name in confirmed:
                self.mark(name)

    # Loops
    def update_clock(self):
        now = datetime.now()
        self.time_label.configure(text=now.strftime("%I:%M:%S %p"))
        if now.date() != self.shown_date:  # midnight passed: start a new day
            self.load_today()
        self.after(1000, self.update_clock)

    def update_frame(self):
        ok, frame = self.cap.read()
        if ok:
            self.recognize(frame)
            draw_results(frame, self.results)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            scale = min(720 / image.width, 560 / image.height)
            size = (int(image.width * scale), int(image.height * scale))
            self.video_image = ctk.CTkImage(light_image=image, size=size)
            self.video_label.configure(image=self.video_image, text="")
        else:
            self.video_label.configure(
                image=self.blank_image, text_color="red",
                text="No picture from the camera.\nClose other apps using it, "
                     "or press 'Switch camera'.")
        self.after(10 if ok else 500, self.update_frame)

    def on_closing(self):
        self.cap.release()
        if self.recognizer:
            self.recognizer.close()
        self.destroy()


if __name__ == "__main__":
    AttendanceApp().mainloop()
