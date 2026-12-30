import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QSpinBox, QVBoxLayout, QWidget, QSizePolicy
)

# YOLO is optional. Manual CSRT tracking works without Ultralytics/PyTorch.
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


def create_csrt_tracker():
    """Create a CSRT tracker across OpenCV version/API differences."""
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError(
        "CSRT tracker is unavailable. Install opencv-contrib-python "
        "and remove any conflicting opencv-python package."
    )


class PIDController:
    """Small PID controller producing a virtual angular velocity (deg/sec)."""
    def __init__(self, kp=35.0, ki=0.0, kd=4.0, max_rate=45.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.max_rate = max_rate
        self.integral = 0.0
        self.previous_error = 0.0
        self.initialized = False

    def reset(self):
        self.integral = 0.0
        self.previous_error = 0.0
        self.initialized = False

    def update(self, error, dt):
        dt = max(0.001, min(float(dt), 0.1))
        self.integral += error * dt
        derivative = 0.0 if not self.initialized else (error - self.previous_error) / dt
        self.previous_error = error
        self.initialized = True
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return float(np.clip(output, -self.max_rate, self.max_rate))


class VideoLabel(QLabel):
    """Video surface that reports drag rectangles in displayed-image coordinates."""
    roi_selected = Signal(object)

    def __init__(self):
        super().__init__("Camera stopped")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background:#10151c;color:#aab4c0;border:1px solid #344050;")
        self._pixmap_size = None
        self._drag_start = None
        self._drag_end = None
        self._image_rect = None
        self.setMouseTracking(True)

    def set_frame(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        scaled = pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._pixmap_size = (w, h)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self._image_rect = (x, y, scaled.width(), scaled.height())
        self.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # The next camera frame will refresh the scaled pixmap.
        self._image_rect = None

    def _to_image_point(self, point):
        if not self._image_rect or not self._pixmap_size:
            return None
        x0, y0, dw, dh = self._image_rect
        x, y = point.x() - x0, point.y() - y0
        if x < 0 or y < 0 or x >= dw or y >= dh:
            return None
        iw, ih = self._pixmap_size
        return (int(x * iw / dw), int(y * ih / dh))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            p = self._to_image_point(event.position().toPoint())
            if p:
                self._drag_start = p
                self._drag_end = p
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_start:
            self._drag_end = self._to_image_point(event.position().toPoint())
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_start and self._drag_end:
            x1, y1 = self._drag_start
            x2, y2 = self._drag_end
            x, y = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            if w >= 8 and h >= 8:
                self.roi_selected.emit((x, y, w, h))
            self._drag_start = self._drag_end = None
        super().mouseReleaseEvent(event)


class GimbalTrackerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Python Visual Tracking & Virtual Gimbal")
        self.resize(1280, 800)
        self.setMinimumSize(1100, 700)

        self.cap = None
        self.current_frame = None
        self.tracker = None
        self.track_box = None
        self.track_mode = "IDLE"
        self.yolo_model = None
        self.yolo_frame_counter = 0
        self.last_detection = None
        self.last_tick = time.monotonic()
        self.pan_angle = 0.0
        self.tilt_angle = 0.0

        # Virtual gimbal stabilization.
        # Angles represent the target's pointing offset from image center.
        # They are calculated from current target position, not accumulated
        # indefinitely from a PID output.
        self.fov_h = 60.0
        self.fov_v = 35.0
        self.tracking_deadband = 0.035       # Ignore small normalized image jitter.
        self.angle_deadband_deg = 0.20       # Hold angle against tiny angular changes.
        self.position_smoothing = 0.80       # 0 = raw; closer to 1 = smoother.
        self.rate_smoothing = 0.75
        self.smoothed_error_x = 0.0
        self.smoothed_error_y = 0.0
        self.filtered_pan_rate = 0.0
        self.filtered_tilt_rate = 0.0

        # Target-position stabilization. Small frame-to-frame box jitter is ignored.
        self.last_accepted_center = None
        self.smoothed_center = None
        self.target_position_deadband_px = 10.0
        self.center_smoothing = 0.82

        # Motion-direction estimation (image-plane velocity + apparent-size trend).
        self.previous_motion_center = None
        self.previous_box_area = None
        self.motion_direction = "—"
        self.range_trend = "—"
        self.motion_velocity_smoothing = 0.70
        self.filtered_velocity_x = 0.0
        self.filtered_velocity_y = 0.0
        self.filtered_area_rate = 0.0

        self.last_fps_time = time.monotonic()
        self.frame_count = 0
        self.fps = 0.0

        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.video.roi_selected.connect(self.start_manual_tracking)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)

        left = QVBoxLayout()
        self.video = VideoLabel()
        left.addWidget(self.video, 1)
        hint = QLabel("Manual mode: drag a rectangle around the target in the video.")
        hint.setStyleSheet("color:#718096;")
        left.addWidget(hint)
        layout.addLayout(left, 3)

        right = QVBoxLayout()
        camera_box = QGroupBox("Camera")
        camera_form = QFormLayout(camera_box)
        self.camera_index = QSpinBox()
        self.camera_index.setRange(0, 20)
        self.camera_index.setValue(0)
        camera_form.addRow("Camera index", self.camera_index)
        camera_buttons = QHBoxLayout()
        self.start_camera_btn = QPushButton("Start camera")
        self.stop_camera_btn = QPushButton("Stop")
        self.start_camera_btn.clicked.connect(self.start_camera)
        self.stop_camera_btn.clicked.connect(self.stop_camera)
        camera_buttons.addWidget(self.start_camera_btn)
        camera_buttons.addWidget(self.stop_camera_btn)
        camera_form.addRow(camera_buttons)
        right.addWidget(camera_box)

        target_box = QGroupBox("Target acquisition")
        target_layout = QVBoxLayout(target_box)
        self.manual_btn = QPushButton("Manual selection")
        self.manual_btn.clicked.connect(self.enable_manual_mode)
        target_layout.addWidget(self.manual_btn)
        auto_row = QHBoxLayout()
        self.class_combo = QComboBox()
        self.class_combo.addItems(["person", "bicycle", "car", "motorcycle", "bus",
                                   "train", "truck", "boat", "bird", "cat", "dog"])
        self.auto_btn = QPushButton("Start auto detection")
        self.auto_btn.clicked.connect(self.start_auto_tracking)
        auto_row.addWidget(self.class_combo, 1)
        auto_row.addWidget(self.auto_btn)
        target_layout.addLayout(auto_row)
        self.stop_track_btn = QPushButton("Unlock target")
        self.stop_track_btn.clicked.connect(self.unlock_target)
        target_layout.addWidget(self.stop_track_btn)
        right.addWidget(target_box)

        telemetry_box = QGroupBox("Target telemetry")
        telemetry = QFormLayout(telemetry_box)
        self.status_label = QLabel("IDLE")
        self.status_label.setStyleSheet("font-weight:bold;color:#d69e2e;")
        self.center_label = QLabel("—")
        self.error_label = QLabel("—")
        self.box_label = QLabel("—")
        self.conf_label = QLabel("—")
        self.motion_label = QLabel("—")
        self.range_trend_label = QLabel("—")
        self.region_label = QLabel("—")
        self.fps_label = QLabel("0")

        # Dynamic telemetry strings must not change the window's size hint.
        # Keep value columns at a fixed width and prevent text wrapping.
        for value_label in (
            self.status_label,
            self.center_label,
            self.error_label,
            self.box_label,
            self.motion_label,
            self.range_trend_label,
            self.region_label,
            self.conf_label,
            self.fps_label,
        ):
            value_label.setMinimumWidth(250)
            value_label.setMaximumWidth(250)
            value_label.setWordWrap(False)
            value_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        telemetry.addRow("Tracking status", self.status_label)
        telemetry.addRow("Target center (px)", self.center_label)
        telemetry.addRow("Image error (px)", self.error_label)
        telemetry.addRow("Bounding box", self.box_label)
        telemetry.addRow("Movement direction", self.motion_label)
        telemetry.addRow("Apparent range trend", self.range_trend_label)
        telemetry.addRow("Screen region", self.region_label)
        telemetry.addRow("Detection confidence", self.conf_label)
        telemetry.addRow("Video FPS", self.fps_label)
        right.addWidget(telemetry_box)

        gimbal_box = QGroupBox("Virtual gimbal")
        gimbal_form = QFormLayout(gimbal_box)
        self.pan_label = QLabel("0.00°")
        self.tilt_label = QLabel("0.00°")
        self.pan_rate_label = QLabel("0.00°/s")
        self.tilt_rate_label = QLabel("0.00°/s")
        self.zoom_label = QLabel("1.0×")
        self.zoom_control = QDoubleSpinBox()
        self.zoom_control.setRange(1.0, 5.0)
        self.zoom_control.setSingleStep(0.1)
        self.zoom_control.setDecimals(1)
        self.zoom_control.setValue(1.0)
        self.zoom_control.setSuffix("×")
        self.zoom_control.valueChanged.connect(self.on_zoom_changed)

        for value_label in (
            self.pan_label,
            self.tilt_label,
            self.pan_rate_label,
            self.tilt_rate_label,
            self.zoom_label,
        ):
            value_label.setMinimumWidth(110)
            value_label.setMaximumWidth(110)
            value_label.setWordWrap(False)
            value_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        gimbal_form.addRow("Simulated pan", self.pan_label)
        gimbal_form.addRow("Simulated tilt", self.tilt_label)
        gimbal_form.addRow("Pan rate", self.pan_rate_label)
        gimbal_form.addRow("Tilt rate", self.tilt_rate_label)
        gimbal_form.addRow("Digital zoom", self.zoom_control)
        gimbal_form.addRow("Zoom status", self.zoom_label)
        reset_btn = QPushButton("Reset virtual gimbal")
        reset_btn.clicked.connect(self.reset_gimbal)
        gimbal_form.addRow(reset_btn)
        right.addWidget(gimbal_box)

        info = QLabel(
            "Simulation only — no commands are sent to physical hardware. "
            "Angles are stabilized pointing offsets derived from target position and camera field of view."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color:#718096;font-size:11px;")
        right.addWidget(info)
        right.addStretch(1)
        layout.addLayout(right, 1)

    def start_camera(self):
        self.stop_camera()
        index = self.camera_index.value()
        # Windows camera backends: DirectShow first (usually best compatibility),
        # then Media Foundation, then OpenCV's automatic backend.
        backends = [
            ("DirectShow", cv2.CAP_DSHOW),
            ("Media Foundation", cv2.CAP_MSMF),
            ("Automatic", cv2.CAP_ANY),
        ]
        self.cap = None
        selected_backend = None
        for backend_name, backend_id in backends:
            candidate = cv2.VideoCapture(index, backend_id)
            if candidate.isOpened():
                # Request HD/30 FPS; the webcam driver may negotiate another mode.
                candidate.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                candidate.set(cv2.CAP_PROP_FPS, 30)
                # Confirm that frames can actually be read, not just that the
                # device handle opened successfully.
                ok, _ = candidate.read()
                if ok:
                    self.cap = candidate
                    selected_backend = backend_name
                    break
            candidate.release()

        if self.cap is None:
            QMessageBox.critical(
                self, "Camera error",
                f"Could not open camera index {index}. Close Camera/Teams/Zoom/browser apps, "
                "check Windows Settings > Privacy & security > Camera, enable camera access "
                "for desktop apps, and try another camera index."
            )
            return
        self.last_tick = time.monotonic()
        self.timer.start(30)
        self.statusBar().showMessage(
            f"Windows camera connected (index {index}, {selected_backend})"
        )

    def stop_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.current_frame = None
        self.unlock_target()
        self.video.clear()
        self.video.setText("Camera stopped")

    def enable_manual_mode(self):
        if self.current_frame is None:
            QMessageBox.information(self, "Camera not running", "Start the camera first.")
            return
        self.unlock_target()
        self.track_mode = "SELECT"
        self.status_label.setText("SELECT TARGET")
        self.status_label.setStyleSheet("font-weight:bold;color:#3182ce;")
        self.statusBar().showMessage("Drag a rectangle around the target in the video.")

    def start_manual_tracking(self, roi):
        """Initialize CSRT from an integer ROI in original camera-frame pixels."""
        if self.current_frame is None:
            return

        try:
            frame_h, frame_w = self.current_frame.shape[:2]

            # OpenCV Tracker.init expects an integer Rect (x, y, width, height).
            # Clamp the ROI to the actual camera frame in case the drag reaches
            # an image edge or the display has been resized.
            x, y, box_w, box_h = (int(round(float(value))) for value in roi)

            x = max(0, min(x, frame_w - 1))
            y = max(0, min(y, frame_h - 1))
            box_w = max(1, min(box_w, frame_w - x))
            box_h = max(1, min(box_h, frame_h - y))

            if box_w < 8 or box_h < 8:
                raise ValueError(
                    "The selected area is too small. Drag a larger rectangle around the target."
                )

            integer_roi = (x, y, box_w, box_h)

            self.tracker = create_csrt_tracker()
            # OpenCV 5.x may return None on success; exceptions indicate failure.
            self.tracker.init(self.current_frame, integer_roi)

            self.track_box = integer_roi
            self.track_mode = "MANUAL"
            self.last_detection = None
            self.last_accepted_center = None
            self.smoothed_center = None

            self.status_label.setText("MANUAL LOCK")
            self.status_label.setStyleSheet("font-weight:bold;color:#38a169;")
            self.statusBar().showMessage(
                f"Manual target acquired: x={x}, y={y}, width={box_w}, height={box_h}"
            )

        except Exception as exc:
            self.tracker = None
            self.track_box = None
            self.track_mode = "SELECT"
            self.status_label.setText("SELECT TARGET")
            self.status_label.setStyleSheet("font-weight:bold;color:#3182ce;")
            QMessageBox.critical(self, "Tracker initialization error", str(exc))

    def start_auto_tracking(self):
        if self.current_frame is None:
            QMessageBox.information(self, "Camera not running", "Start the camera first.")
            return
        if YOLO is None:
            QMessageBox.critical(
                self, "Ultralytics not installed",
                "Automatic detection needs Ultralytics. Run: pip install ultralytics"
            )
            return
        if self.yolo_model is None:
            try:
                self.statusBar().showMessage("Loading YOLO model (first run downloads yolov8n.pt)...")
                QApplication.processEvents()
                self.yolo_model = YOLO("yolov8n.pt")
            except Exception as exc:
                QMessageBox.critical(self, "YOLO error", str(exc))
                return
        self.tracker = None
        self.track_box = None
        self.last_detection = None
        self.last_accepted_center = None
        self.smoothed_center = None
        self._reset_motion_estimator()
        self.track_mode = "AUTO"
        self.yolo_frame_counter = 0
        self.status_label.setText("AUTO SEARCH")
        self.status_label.setStyleSheet("font-weight:bold;color:#3182ce;")

    def unlock_target(self):
        self.tracker = None
        self.track_box = None
        self.last_detection = None
        self.last_accepted_center = None
        self.smoothed_center = None
        self._reset_motion_estimator()
        self.track_mode = "IDLE"
        self.status_label.setText("IDLE")
        self.status_label.setStyleSheet("font-weight:bold;color:#d69e2e;")
        self.center_label.setText("—")
        self.error_label.setText("—")
        self.box_label.setText("—")
        self.conf_label.setText("—")
        self.smoothed_error_x = 0.0
        self.smoothed_error_y = 0.0
        self.filtered_pan_rate = 0.0
        self.filtered_tilt_rate = 0.0
        self.pan_rate_label.setText("0.00°/s")
        self.tilt_rate_label.setText("0.00°/s")

    def reset_gimbal(self):
        self.pan_angle = self.tilt_angle = 0.0
        self.smoothed_error_x = 0.0
        self.smoothed_error_y = 0.0
        self.filtered_pan_rate = 0.0
        self.filtered_tilt_rate = 0.0
        self.last_accepted_center = None
        self.smoothed_center = None
        self._update_gimbal_labels(0.0, 0.0)

    def _reset_motion_estimator(self):
        self.previous_motion_center = None
        self.previous_box_area = None
        self.motion_direction = "—"
        self.range_trend = "—"
        self.filtered_velocity_x = 0.0
        self.filtered_velocity_y = 0.0
        self.filtered_area_rate = 0.0
        if hasattr(self, "motion_label"):
            self.motion_label.setText("—")
            self.range_trend_label.setText("—")

    def _update_motion_estimator(self, center_x, center_y, box_width, box_height, dt, frame_width):
        """Estimate 2-D image motion and apparent approach/recession from box size."""
        dt = max(0.001, min(float(dt), 0.2))
        area = max(1.0, float(box_width) * float(box_height))

        if self.previous_motion_center is None or self.previous_box_area is None:
            self.previous_motion_center = (center_x, center_y)
            self.previous_box_area = area
            self.motion_direction = "Stationary"
            self.range_trend = "Insufficient history"
            self.motion_label.setText(self.motion_direction)
            self.range_trend_label.setText(self.range_trend)
            return

        prev_x, prev_y = self.previous_motion_center
        raw_vx = (center_x - prev_x) / dt
        raw_vy = (center_y - prev_y) / dt

        beta = self.motion_velocity_smoothing
        self.filtered_velocity_x = beta * self.filtered_velocity_x + (1.0 - beta) * raw_vx
        self.filtered_velocity_y = beta * self.filtered_velocity_y + (1.0 - beta) * raw_vy

        # Positive area growth means the subject occupies more image pixels.
        area_rate = ((area / self.previous_box_area) - 1.0) / dt
        self.filtered_area_rate = beta * self.filtered_area_rate + (1.0 - beta) * area_rate

        # Thresholds suppress normal detector/CSRT jitter.
        direction_threshold = max(18.0, frame_width * 0.035)  # pixels/second
        vx, vy = self.filtered_velocity_x, self.filtered_velocity_y

        # The camera preview is treated as a mirrored operator view:
        # invert horizontal labels so they match the direction the operator sees.
        horizontal = "Left" if vx > direction_threshold else (
            "Right" if vx < -direction_threshold else ""
        )
        vertical = "Down" if vy > direction_threshold else (
            "Up" if vy < -direction_threshold else ""
        )

        if horizontal and vertical:
            direction = f"{vertical}-{horizontal}"
        elif horizontal:
            direction = horizontal
        elif vertical:
            direction = vertical
        else:
            direction = "Stationary"

        # Area changes are only an apparent range cue, not a true distance measurement.
        if self.filtered_area_rate > 0.10:
            range_text = "Closer (apparent)"
        elif self.filtered_area_rate < -0.10:
            range_text = "Away (apparent)"
        else:
            range_text = "No clear change"

        self.motion_direction = direction
        self.range_trend = range_text
        self.motion_label.setText(
            f"{direction}  |  X: {vx:+.0f}, Y: {vy:+.0f} px/s"
        )
        self.range_trend_label.setText(
            f"{range_text}  |  size change: {self.filtered_area_rate * 100:+.1f}%/s"
        )

        self.previous_motion_center = (center_x, center_y)
        self.previous_box_area = area

    def _detect_yolo(self, frame):
        class_name = self.class_combo.currentText()
        results = self.yolo_model.predict(frame, imgsz=640, conf=0.35, verbose=False)
        candidates = []
        for result in results:
            names = result.names
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                label = names.get(cls_id, str(cls_id))
                if label != class_name:
                    continue
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                conf = float(box.conf[0].item())
                candidates.append((x1, y1, x2 - x1, y2 - y1, conf))
        if not candidates:
            return None

        # If a target was already acquired, prefer the nearest detection of the
        # selected class to reduce switching between multiple same-class objects.
        if self.last_accepted_center is not None:
            previous_x, previous_y = self.last_accepted_center

            def association_cost(item):
                x, y, bw, bh, conf = item
                cx = x + bw / 2.0
                cy = y + bh / 2.0
                distance = ((cx - previous_x) ** 2 + (cy - previous_y) ** 2) ** 0.5
                return distance - (conf * 20.0)

            return min(candidates, key=association_cost)

        return max(candidates, key=lambda item: item[4])

    def on_zoom_changed(self, value):
        self.zoom_label.setText(f"{value:.1f}×")

    def apply_virtual_zoom(self, frame):
        """
        Simulate a zoom lens by cropping around the image center and resizing.
        Tracking continues on the original full-resolution frame, so changing
        zoom does not invalidate the CSRT tracker or YOLO image coordinates.
        """
        zoom = float(self.zoom_control.value())
        if zoom <= 1.001:
            return frame

        height, width = frame.shape[:2]
        crop_w = max(2, int(width / zoom))
        crop_h = max(2, int(height / zoom))
        center_x, center_y = width // 2, height // 2

        x1 = max(0, min(width - crop_w, center_x - crop_w // 2))
        y1 = max(0, min(height - crop_h, center_y - crop_h // 2))
        crop = frame[y1:y1 + crop_h, x1:x1 + crop_w]
        return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)

    def update_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.statusBar().showMessage("Camera frame unavailable")
            return
        self.current_frame = frame
        h, w = frame.shape[:2]
        now = time.monotonic()
        dt = now - self.last_tick
        self.last_tick = now

        self.frame_count += 1
        if now - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (now - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = now
        self.fps_label.setText(f"{self.fps:.1f}")

        confidence = None
        box = None
        target_center_x_for_display = None

        if self.track_mode == "MANUAL" and self.tracker is not None:
            success, tracked = self.tracker.update(frame)
            if success:
                box = tuple(map(float, tracked))
            else:
                self.status_label.setText("TRACK LOST")
                self.status_label.setStyleSheet("font-weight:bold;color:#e53e3e;")
                self.track_mode = "LOST"

        elif self.track_mode == "AUTO":
            self.yolo_frame_counter += 1
            # Run detector every third frame to reduce CPU/GPU load.
            if self.yolo_frame_counter % 3 == 1:
                self.last_detection = self._detect_yolo(frame)
            if self.last_detection is not None:
                x, y, bw, bh, confidence = self.last_detection
                box = (x, y, bw, bh)
                self.status_label.setText("AUTO LOCK")
                self.status_label.setStyleSheet("font-weight:bold;color:#38a169;")
            else:
                self.status_label.setText("AUTO SEARCH")
                self.status_label.setStyleSheet("font-weight:bold;color:#3182ce;")

        if box is not None:
            x, y, bw, bh = box
            measured_cx = x + bw / 2.0
            measured_cy = y + bh / 2.0

            # Ignore small changes in the measured box center. This prevents
            # detector/tracker jitter from continuously changing the gimbal readout.
            if self.last_accepted_center is None:
                accepted_cx, accepted_cy = measured_cx, measured_cy
                self.last_accepted_center = (accepted_cx, accepted_cy)
                self.smoothed_center = (accepted_cx, accepted_cy)
            else:
                last_x, last_y = self.last_accepted_center
                movement = ((measured_cx - last_x) ** 2 +
                            (measured_cy - last_y) ** 2) ** 0.5

                if movement >= self.target_position_deadband_px:
                    self.last_accepted_center = (measured_cx, measured_cy)

                accepted_cx, accepted_cy = self.last_accepted_center

                # Exponential smoothing of accepted target position.
                sx, sy = self.smoothed_center
                alpha = self.center_smoothing
                self.smoothed_center = (
                    alpha * sx + (1.0 - alpha) * accepted_cx,
                    alpha * sy + (1.0 - alpha) * accepted_cy
                )

            cx, cy = self.smoothed_center

            # Convert source-frame target center into the zoomed preview's
            # horizontal coordinate so zone classification matches the display.
            zoom = float(self.zoom_control.value())
            if zoom > 1.001:
                crop_w = max(2, int(w / zoom))
                crop_x = max(0, min(w - crop_w, (w // 2) - (crop_w // 2)))
                target_center_x_for_display = (cx - crop_x) * (w / crop_w)
            else:
                target_center_x_for_display = cx

            self._update_motion_estimator(cx, cy, bw, bh, dt, w)
            err_x = cx - w / 2.0
            err_y = cy - h / 2.0
            norm_x = err_x / max(1.0, w / 2.0)
            norm_y = err_y / max(1.0, h / 2.0)

            # A small center deadband makes a centered target read exactly zero.
            if abs(norm_x) < self.tracking_deadband:
                norm_x = 0.0
            if abs(norm_y) < self.tracking_deadband:
                norm_y = 0.0

            previous_pan = self.pan_angle
            previous_tilt = self.tilt_angle

            # Absolute pointing offsets: no PID integration and no cumulative drift.
            desired_pan = norm_x * (self.fov_h / 2.0)
            desired_tilt = -norm_y * (self.fov_v / 2.0)

            self.pan_angle = float(np.clip(
                desired_pan, -self.fov_h / 2.0, self.fov_h / 2.0
            ))
            self.tilt_angle = float(np.clip(
                desired_tilt, -self.fov_v / 2.0, self.fov_v / 2.0
            ))

            # Angular rates are display telemetry only; they do not drive angle.
            safe_dt = max(0.001, min(float(dt), 0.1))
            raw_pan_rate = (self.pan_angle - previous_pan) / safe_dt
            raw_tilt_rate = (self.tilt_angle - previous_tilt) / safe_dt

            beta = self.rate_smoothing
            self.filtered_pan_rate = (
                beta * self.filtered_pan_rate + (1.0 - beta) * raw_pan_rate
            )
            self.filtered_tilt_rate = (
                beta * self.filtered_tilt_rate + (1.0 - beta) * raw_tilt_rate
            )

            # Suppress tiny displayed rates once the angle has settled.
            if abs(self.filtered_pan_rate) < 0.15:
                self.filtered_pan_rate = 0.0
            if abs(self.filtered_tilt_rate) < 0.15:
                self.filtered_tilt_rate = 0.0

            pan_rate = self.filtered_pan_rate
            tilt_rate = self.filtered_tilt_rate

            self.center_label.setText(f"{cx:.0f}, {cy:.0f}")
            self.error_label.setText(f"{err_x:+.0f}, {err_y:+.0f}")
            self.box_label.setText(f"{bw:.0f} × {bh:.0f}")
            self.conf_label.setText(f"{confidence:.2f}" if confidence is not None else "CSRT")
            self._update_gimbal_labels(pan_rate, tilt_rate)

            color = (60, 220, 120)
            p1 = (int(x), int(y))
            p2 = (int(x + bw), int(y + bh))
            cv2.rectangle(frame, p1, p2, color, 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 255, 255), -1)
            cv2.putText(frame, f"TARGET {self.track_mode}", (int(x), max(25, int(y) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        else:
            self.filtered_pan_rate = 0.0
            self.filtered_tilt_rate = 0.0
            self.filtered_velocity_x = 0.0
            self.filtered_velocity_y = 0.0
            self.filtered_area_rate = 0.0
            self.motion_label.setText("Target not currently tracked")
            self.range_trend_label.setText("Unknown")
            self._update_gimbal_labels(0.0, 0.0)

        # Fixed image-center reticle and rule-of-thirds style center marker.
        cv2.drawMarker(frame, (w // 2, h // 2), (255, 220, 0),
                       cv2.MARKER_CROSS, 24, 1)
        cv2.putText(frame, f"FPS {self.fps:.1f}", (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if self.track_mode == "SELECT":
            cv2.putText(frame, "DRAG TO SELECT TARGET", (15, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

        # Apply virtual optical zoom to the displayed feed only. Tracking remains
        # anchored to the unzoomed camera frame to preserve stable coordinates.
        display_frame = self.apply_virtual_zoom(frame)

        # Divide the visible camera preview into three vertical regions:
        # left = 0–40%, center = 40–60%, right = 60–100%.
        display_h, display_w = display_frame.shape[:2]
        left_boundary = int(display_w * 0.40)
        right_boundary = int(display_w * 0.60)

        # Draw persistent region divider lines and labels.
        line_color = (0, 210, 255)  # yellow/cyan in BGR
        cv2.line(display_frame, (left_boundary, 0),
                 (left_boundary, display_h), line_color, 2)
        cv2.line(display_frame, (right_boundary, 0),
                 (right_boundary, display_h), line_color, 2)

        cv2.putText(display_frame, "LEFT", (max(12, int(display_w * 0.16)), 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(display_frame, "CENTER", (left_boundary + 8, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(display_frame, "RIGHT", (int(display_w * 0.78), 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        if target_center_x_for_display is not None and self.track_mode in ("MANUAL", "AUTO"):
            if target_center_x_for_display < left_boundary:
                screen_region = "LEFT"
                region_color = (255, 255, 255)
            elif target_center_x_for_display > right_boundary:
                screen_region = "RIGHT"
                region_color = (255, 255, 255)
            else:
                screen_region = "CENTER"
                region_color = (0, 255, 0)

            self.region_label.setText(screen_region)

            # Prominent live message indicates which zone contains the tracked target.
            message = f"TARGET: {screen_region}"
            text_size = cv2.getTextSize(
                message, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
            )[0]
            text_x = max(10, (display_w - text_size[0]) // 2)
            cv2.rectangle(
                display_frame,
                (text_x - 8, display_h - 48),
                (text_x + text_size[0] + 8, display_h - 12),
                (20, 20, 20), -1
            )
            cv2.putText(
                display_frame, message, (text_x, display_h - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, region_color, 2
            )
        else:
            self.region_label.setText("—")

        self.video.set_frame(display_frame)

    def _update_gimbal_labels(self, pan_rate, tilt_rate):
        self.pan_label.setText(f"{self.pan_angle:+.2f}°")
        self.tilt_label.setText(f"{self.tilt_angle:+.2f}°")
        self.pan_rate_label.setText(f"{pan_rate:+.2f}°/s")
        self.tilt_rate_label.setText(f"{tilt_rate:+.2f}°/s")

    def closeEvent(self, event):
        self.stop_camera()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = GimbalTrackerApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
