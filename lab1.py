import sys
import time

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

FACE_CASCADE = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")
EYE_CASCADE = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_eye.xml")
EYE_GLASSES_CASCADE = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

MIN_WORK_WIDTH = 1600
CAMERA_WORK_WIDTH = 1000
EYE_ROI_WIDTH = 200
CLAHE = cv.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

FACE_COLOR = (255, 255, 255)
EYE_COLOR = (0, 0, 255)


def find_candidates(image_bgr, work_width=MIN_WORK_WIDTH):
    raw = cv.cvtColor(image_bgr, cv.COLOR_BGR2GRAY)

    k = max(1.0, work_width / raw.shape[1])
    if k > 1:
        raw = cv.resize(raw, None, fx=k, fy=k, interpolation=cv.INTER_CUBIC)
    work = cv.equalizeHist(raw)

    faces = FACE_CASCADE.detectMultiScale(work, scaleFactor=1.1, minNeighbors=6, minSize=(50, 50))

    candidates = []
    for (x, y, w, h) in faces:
        top = y + h * 3 // 20
        roi = raw[top:y + h * 3 // 5, x:x + w]
        s = EYE_ROI_WIDTH / w
        roi = cv.resize(roi, None, fx=s, fy=s, interpolation=cv.INTER_CUBIC)
        roi = CLAHE.apply(roi)
        eyes = []
        for cascade in (EYE_CASCADE, EYE_GLASSES_CASCADE):
            found = cascade.detectMultiScale(roi, scaleFactor=1.05, minNeighbors=4,
                                             minSize=(EYE_ROI_WIDTH // 10, EYE_ROI_WIDTH // 10),
                                             maxSize=(EYE_ROI_WIDTH // 2, EYE_ROI_WIDTH // 2))
            picked = []
            for e in sorted(found, key=lambda e: -e[2]):
                if not any(center_inside(tuple(e), tuple(p)) or center_inside(tuple(p), tuple(e)) for p in picked):
                    picked.append(e)
                if len(picked) == 2:
                    break
            if len(picked) > len(eyes):
                eyes = picked
            if len(eyes) == 2:
                break
        face = tuple(int(v / k) for v in (x, y, w, h))
        eyes = [(int((x + ex / s) / k), int((top + ey / s) / k), int(ew / s / k), int(eh / s / k))
                for (ex, ey, ew, eh) in eyes]
        candidates.append((face, eyes))
    return candidates


def center_inside(face, box):
    x, y, w, h = face
    bx, by, bw, bh = box
    cx, cy = x + w / 2, y + h / 2
    return bx <= cx <= bx + bw and by <= cy <= by + bh


def has_eye_pair(face, eyes):
    if len(eyes) < 2:
        return False
    w = face[2]
    (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes[:2]
    dx = abs((x1 + w1 / 2) - (x2 + w2 / 2))
    dy = abs((y1 + h1 / 2) - (y2 + h2 / 2))
    return dx >= 0.2 * w and dy <= 0.2 * w


def filter_candidates(candidates, require_eyes=True):
    if require_eyes:
        candidates = [c for c in candidates if has_eye_pair(*c)]
    candidates = sorted(candidates, key=lambda c: (-len(c[1]), -c[0][2]))
    kept = []
    for face, eyes in candidates:
        if any(center_inside(face, k) for k, _ in kept):
            continue
        kept.append((face, eyes))
    return kept


def draw_faces(image_bgr, kept):
    result = image_bgr.copy()
    thickness = max(2, image_bgr.shape[1] // 300)
    for (x, y, w, h), eyes in kept:
        cv.rectangle(result, (x, y), (x + w, y + h), FACE_COLOR, thickness + 2)
        for (ex, ey, ew, eh) in eyes:
            cv.rectangle(result, (ex, ey), (ex + ew, ey + eh), EYE_COLOR, thickness)
    return result, len(kept), sum(len(e) for _, e in kept)


def detect_faces_and_eyes(image_bgr, require_eyes=True, work_width=MIN_WORK_WIDTH):
    return draw_faces(image_bgr, filter_candidates(find_candidates(image_bgr, work_width), require_eyes))


class FaceTracker:
    CONFIRM_FRAMES = 30
    HOLD_FRAMES = 4
    SMOOTH = 0.5

    def __init__(self):
        self.tracks = []
        self.frame = 0

    def update(self, candidates, require_eyes=True):
        self.frame += 1
        for face, eyes in filter_candidates(candidates, require_eyes=False):
            track = next((t for t in self.tracks
                          if center_inside(face, t["box"]) or center_inside(t["box"], face)), None)
            if track is None:
                track = {"box": face, "eyes": [], "last_seen": 0, "last_confirmed": -10 ** 9}
                self.tracks.append(track)
            else:
                track["box"] = tuple(int(self.SMOOTH * o + (1 - self.SMOOTH) * n)
                                     for o, n in zip(track["box"], face))
            track["last_seen"] = self.frame
            if has_eye_pair(face, eyes):
                track["last_confirmed"] = self.frame
            if eyes:
                track["eyes"] = eyes
            elif self.frame - track["last_confirmed"] > 3:
                track["eyes"] = []
        self.tracks = [t for t in self.tracks if self.frame - t["last_seen"] <= self.HOLD_FRAMES]
        shown = []
        for t in self.tracks:
            if require_eyes and self.frame - t["last_confirmed"] > self.CONFIRM_FRAMES:
                continue
            shown.append((t["box"], t["eyes"] if self.frame - t["last_seen"] == 0 else []))
        return shown


def read_image(path):
    return cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)


def save_image(path, image_bgr):
    ok, buf = cv.imencode(".png" if path.lower().endswith(".png") else ".jpg", image_bgr)
    if ok:
        buf.tofile(path)


IMAGE_FILTER = "Изображения (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;Все файлы (*)"


class ImageView(QLabel):

    def __init__(self, placeholder=""):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background:#ddd; color:#555; border:1px solid #aaa;")
        self._pixmap = None

    def set_image(self, image_bgr):
        rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        self._update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update()

    def _update(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Приложение OpenCV — ЛР1: поиск лиц и глаз")
        self.resize(1100, 620)

        self.capture = None
        self.source = None
        self.result = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.camera_tick)

        self.left = ImageView("Исходное изображение")
        self.right = ImageView("Результат")
        views = QHBoxLayout()
        views.addWidget(self.left)
        views.addWidget(self.right)

        btn_open = QPushButton("Выбрать изображение")
        btn_open.clicked.connect(self.open_image)
        self.cam_index = QLineEdit("0")
        self.cam_index.setFixedWidth(40)
        self.cam_btn = QPushButton("Включить веб-камеру")
        self.cam_btn.clicked.connect(self.toggle_camera)
        btn_save = QPushButton("Сохранить результат")
        btn_save.clicked.connect(self.save_result)
        self.require_eyes = QCheckBox("Лицо только с глазами")
        self.require_eyes.setChecked(True)
        self.require_eyes.toggled.connect(self.reprocess)

        bar = QHBoxLayout()
        bar.addWidget(btn_open)
        bar.addWidget(QLabel("Камера №"))
        bar.addWidget(self.cam_index)
        bar.addWidget(self.cam_btn)
        bar.addWidget(btn_save)
        bar.addWidget(self.require_eyes)
        bar.addStretch()

        self.status = QLabel("")
        layout = QVBoxLayout(self)
        layout.addLayout(views, 1)
        layout.addLayout(bar)
        layout.addWidget(self.status)

    def open_image(self):
        self.stop_camera()
        path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", "", IMAGE_FILTER)
        if not path:
            return
        img = read_image(path)
        if img is None:
            QMessageBox.critical(self, "Ошибка", "Не удалось открыть изображение")
            return
        self.source = img
        self.left.set_image(img)
        self.reprocess()

    def reprocess(self):
        if self.source is None or self.capture is not None:
            return
        t0 = time.perf_counter()
        self.result, n_faces, n_eyes = detect_faces_and_eyes(self.source, self.require_eyes.isChecked())
        dt = time.perf_counter() - t0
        self.status.setText(f"Лиц: {n_faces}, глаз: {n_eyes}, время обработки: {dt:.3f} с")
        self.right.set_image(self.result)

    def save_result(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить результат", "result.jpg", "JPEG (*.jpg);;PNG (*.png)")
        if path:
            save_image(path, self.result)

    def toggle_camera(self):
        if self.capture is not None:
            self.stop_camera()
            return
        try:
            idx = int(self.cam_index.text())
        except ValueError:
            idx = 0
        cap = cv.VideoCapture(idx)
        if not cap.isOpened():
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть камеру №{idx}.\n"
                                 "На macOS разрешите доступ к камере для терминала/VS Code\n"
                                 "(Системные настройки → Конфиденциальность → Камера).")
            return
        self.capture = cap
        self.tracker = FaceTracker()
        self.cam_btn.setText("Выключить веб-камеру")
        self.last_time = time.perf_counter()
        self.timer.start(0)

    def stop_camera(self):
        self.timer.stop()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            self.cam_btn.setText("Включить веб-камеру")

    def camera_tick(self):
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            return
        frame = cv.flip(frame, 1)
        self.source = frame
        candidates = find_candidates(frame, CAMERA_WORK_WIDTH)
        kept = self.tracker.update(candidates, self.require_eyes.isChecked())
        self.result, n_faces, n_eyes = draw_faces(frame, kept)
        now = time.perf_counter()
        fps = 1.0 / max(now - self.last_time, 1e-6)
        self.last_time = now
        self.status.setText(f"Камера: лиц {n_faces}, глаз {n_eyes}, {fps:.1f} кадр/с")
        self.left.set_image(frame)
        self.right.set_image(self.result)

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = App()
    window.show()
    sys.exit(app.exec())
