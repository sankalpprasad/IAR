
import sys
import time
import csv
from pathlib import Path
from datetime import datetime, timezone

from pymavlink import mavutil

from PySide6.QtCore import QThread, Signal, QTimer, Qt
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QGridLayout, QGroupBox,
    QComboBox
)


# ==========================================
# CONFIGURATION
# ==========================================

SERIAL_PORT = "/dev/cu.usbmodem11101"
BAUD_RATE = 115200
GPS_RATE_HZ = 5

CSV_FILE = Path("gps_log.csv")


# ==========================================
# GPS BACKGROUND WORKER
# ==========================================

class GPSWorker(QThread):

    gps_update = Signal(dict)
    status_update = Signal(str)
    error_update = Signal(str)

    def __init__(self, port, baud):
        super().__init__()

        self.port = port
        self.baud = baud
        self.running = True
        self.vehicle = None

    def stop(self):
        self.running = False

    def request_rate(self, message_name):

        message_id = getattr(
            mavutil.mavlink,
            f"MAVLINK_MSG_ID_{message_name}"
        )

        self.vehicle.mav.command_long_send(
            self.vehicle.target_system,
            self.vehicle.target_component,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
            0,
            message_id,
            int(1_000_000 / GPS_RATE_HZ),
            0, 0, 0, 0, 0
        )

    def process_gps(self, msg):

        msg_type = msg.get_type()

        fix = msg.fix_type

        def scaled(value, divisor, invalid):
            if value is None or value == invalid:
                return None
            return value / divisor

        def accuracy(field):
            value = getattr(msg, field, None)

            if value is None or value in (0, 0xFFFFFFFF):
                return None

            return value / 1000

        data = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "gps_source": (
                "GPS1" if msg_type == "GPS_RAW_INT"
                else "GPS2"
            ),

            "fix_type": fix,

            "fix_description": {
                0: "NO GPS",
                1: "NO FIX",
                2: "2D FIX",
                3: "3D FIX",
                4: "DGPS",
                5: "RTK FLOAT",
                6: "RTK FIXED"
            }.get(fix, "UNKNOWN"),

            "valid": fix >= 2,

            "latitude": (
                msg.lat / 1e7 if fix >= 2 else None
            ),

            "longitude": (
                msg.lon / 1e7 if fix >= 2 else None
            ),

            "altitude": (
                msg.alt / 1000 if fix >= 2 else None
            ),

            "speed": scaled(msg.vel, 100, 65535),

            "course": scaled(msg.cog, 100, 65535),

            "satellites": (
                None if msg.satellites_visible == 255
                else msg.satellites_visible
            ),

            "hdop": scaled(msg.eph, 100, 65535),

            "vdop": scaled(msg.epv, 100, 65535),

            "h_acc": accuracy("h_acc"),

            "v_acc": accuracy("v_acc"),

            "vel_acc": accuracy("vel_acc"),

            "hdg_acc": scaled(
                getattr(msg, "hdg_acc", None),
                100000,
                0xFFFFFFFF
            ),

            "gps_time": getattr(msg, "time_usec", None)
        }

        return data

    def run(self):

        try:

            self.status_update.emit("CONNECTING")

            self.vehicle = mavutil.mavlink_connection(
                self.port,
                baud=self.baud
            )

            heartbeat = self.vehicle.wait_heartbeat(
                timeout=15
            )

            if heartbeat is None:
                raise TimeoutError(
                    "No MAVLink heartbeat received"
                )

            self.status_update.emit("CONNECTED")

            self.request_rate("GPS_RAW_INT")
            self.request_rate("GPS2_RAW")

            self.status_update.emit("ACQUIRING GPS")

            while self.running:

                msg = self.vehicle.recv_match(
                    type=["GPS_RAW_INT", "GPS2_RAW"],
                    blocking=True,
                    timeout=1
                )

                if msg is None:
                    continue

                data = self.process_gps(msg)

                self.gps_update.emit(data)

        except Exception as error:

            self.error_update.emit(str(error))
            self.status_update.emit("ERROR")

        finally:

            if self.vehicle:
                self.vehicle.close()

            self.status_update.emit("DISCONNECTED")


# ==========================================
# MAIN GUI
# ==========================================

class GPSDashboard(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "EOIR Ground Station - GPS Monitor"
        )

        self.resize(1100, 750)

        self.worker = None
        self.last_update = None
        self.csv_file = None
        self.csv_writer = None

        self.setStyleSheet("""
            QMainWindow {
                background: #101820;
            }

            QWidget {
                color: #EAF2F8;
                font-family: Arial;
                font-size: 13px;
            }

            QGroupBox {
                background: #1B2938;
                border: 1px solid #34495E;
                border-radius: 10px;
                margin-top: 12px;
                padding: 15px;
                font-weight: bold;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
            }

            QLabel#value {
                font-size: 23px;
                font-weight: bold;
                color: #64D8CB;
            }

            QLabel#unit {
                color: #AAB7B8;
                font-size: 11px;
            }

            QPushButton {
                background: #2874A6;
                border: none;
                border-radius: 6px;
                padding: 10px 18px;
                font-weight: bold;
            }

            QPushButton:hover {
                background: #3498DB;
            }

            QPushButton:disabled {
                background: #566573;
            }

            QComboBox {
                background: #1B2938;
                padding: 8px;
                border: 1px solid #34495E;
                border-radius: 5px;
            }
        """)

        self.build_ui()

        self.stale_timer = QTimer(self)
        self.stale_timer.timeout.connect(
            self.check_connection
        )
        self.stale_timer.start(1000)

    # ======================================
    # UI CONSTRUCTION
    # ======================================

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main = QVBoxLayout(central)
        main.setSpacing(15)

        # Header

        header = QHBoxLayout()

        title = QLabel("GPS GROUND STATION")
        title.setStyleSheet(
            "font-size: 24px; font-weight: bold;"
        )

        self.connection_status = QLabel("DISCONNECTED")
        self.connection_status.setStyleSheet(
            "color: #F39C12; font-weight: bold;"
        )

        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.connection_status)

        main.addLayout(header)

        # Connection controls

        connection_box = QGroupBox("FLIGHT CONTROLLER")

        connection_layout = QHBoxLayout(
            connection_box
        )

        self.port_select = QComboBox()

        self.port_select.addItem(SERIAL_PORT)

        self.connect_button = QPushButton("CONNECT")
        self.disconnect_button = QPushButton("STOP")

        self.disconnect_button.setEnabled(False)

        self.connect_button.clicked.connect(
            self.connect_gps
        )

        self.disconnect_button.clicked.connect(
            self.disconnect_gps
        )

        connection_layout.addWidget(
            QLabel("USB PORT:")
        )

        connection_layout.addWidget(
            self.port_select
        )

        connection_layout.addWidget(
            self.connect_button
        )

        connection_layout.addWidget(
            self.disconnect_button
        )

        main.addWidget(connection_box)

        # Position cards

        position_box = QGroupBox("GPS POSITION")

        position_layout = QGridLayout(
            position_box
        )

        self.latitude = self.create_value(
            position_layout, 0, 0,
            "LATITUDE", "degrees"
        )

        self.longitude = self.create_value(
            position_layout, 0, 1,
            "LONGITUDE", "degrees"
        )

        self.altitude = self.create_value(
            position_layout, 1, 0,
            "ALTITUDE MSL", "metres"
        )

        self.speed = self.create_value(
            position_layout, 1, 1,
            "GROUND SPEED", "m/s"
        )

        main.addWidget(position_box)

        # GPS quality

        quality_box = QGroupBox("GPS RECEIVER STATUS")

        quality_layout = QGridLayout(
            quality_box
        )

        self.fix = self.create_value(
            quality_layout, 0, 0,
            "FIX TYPE", ""
        )

        self.satellites = self.create_value(
            quality_layout, 0, 1,
            "SATELLITES", ""
        )

        self.hdop = self.create_value(
            quality_layout, 1, 0,
            "HDOP", ""
        )

        self.vdop = self.create_value(
            quality_layout, 1, 1,
            "VDOP", ""
        )

        main.addWidget(quality_box)

        # Additional telemetry

        telemetry_box = QGroupBox(
            "ADDITIONAL GPS TELEMETRY"
        )

        telemetry_layout = QGridLayout(
            telemetry_box
        )

        self.course = self.create_value(
            telemetry_layout, 0, 0,
            "COURSE", "degrees"
        )

        self.source = self.create_value(
            telemetry_layout, 0, 1,
            "GPS SOURCE", ""
        )

        self.h_acc = self.create_value(
            telemetry_layout, 1, 0,
            "HORIZONTAL ACCURACY", "metres"
        )

        self.v_acc = self.create_value(
            telemetry_layout, 1, 1,
            "VERTICAL ACCURACY", "metres"
        )

        self.velocity_accuracy = self.create_value(
            telemetry_layout, 2, 0,
            "VELOCITY ACCURACY", "m/s"
        )

        self.heading_accuracy = self.create_value(
            telemetry_layout, 2, 1,
            "HEADING ACCURACY", "degrees"
        )

        main.addWidget(telemetry_box)

        # Footer

        self.timestamp = QLabel(
            "Last GPS update: --"
        )

        self.timestamp.setStyleSheet(
            "color: #AAB7B8;"
        )

        main.addWidget(self.timestamp)

        self.message = QLabel(
            "Connect to Cube Orange+ to begin."
        )

        self.message.setStyleSheet(
            "color: #AAB7B8;"
        )

        main.addWidget(self.message)

    # ======================================
    # VALUE WIDGET
    # ======================================

    def create_value(
        self, layout, row, col, title, unit
    ):

        container = QWidget()

        box = QVBoxLayout(container)
        box.setContentsMargins(8, 8, 8, 8)

        name = QLabel(title)
        name.setStyleSheet(
            "color: #AAB7B8; font-size: 11px;"
        )

        value = QLabel("--")
        value.setObjectName("value")

        units = QLabel(unit)
        units.setObjectName("unit")

        box.addWidget(name)
        box.addWidget(value)
        box.addWidget(units)

        layout.addWidget(container, row, col)

        return value

    # ======================================
    # CONNECTION
    # ======================================

    def connect_gps(self):

        port = self.port_select.currentText()

        self.worker = GPSWorker(
            port,
            BAUD_RATE
        )

        self.worker.gps_update.connect(
            self.update_dashboard
        )

        self.worker.status_update.connect(
            self.update_status
        )

        self.worker.error_update.connect(
            self.show_error
        )

        self.worker.start()

        self.connect_button.setEnabled(False)
        self.disconnect_button.setEnabled(True)

        self.message.setText(
            "Starting GPS acquisition..."
        )

        # Start CSV logging

        self.csv_file = open(
            CSV_FILE,
            "w",
            newline=""
        )

        self.csv_writer = None

    def disconnect_gps(self):

        if self.worker and self.worker.isRunning():

            self.worker.stop()
            self.worker.wait(3000)

        self.connect_button.setEnabled(True)
        self.disconnect_button.setEnabled(False)

        self.close_csv()

    def close_csv(self):

        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

    # ======================================
    # LIVE DATA UPDATE
    # ======================================

    def update_dashboard(self, data):

        self.last_update = time.monotonic()

        def fmt(value, decimals=6):

            if value is None:
                return "--"

            return f"{value:.{decimals}f}"

        self.latitude.setText(
            fmt(data["latitude"])
        )

        self.longitude.setText(
            fmt(data["longitude"])
        )

        self.altitude.setText(
            fmt(data["altitude"], 2)
        )

        self.speed.setText(
            fmt(data["speed"], 2)
        )

        self.fix.setText(
            data["fix_description"]
        )

        self.satellites.setText(
            str(data["satellites"])
            if data["satellites"] is not None
            else "--"
        )

        self.hdop.setText(
            fmt(data["hdop"], 2)
        )

        self.vdop.setText(
            fmt(data["vdop"], 2)
        )

        self.course.setText(
            fmt(data["course"], 2)
        )

        self.source.setText(
            data["gps_source"]
        )

        self.h_acc.setText(
            fmt(data["h_acc"], 2)
        )

        self.v_acc.setText(
            fmt(data["v_acc"], 2)
        )

        self.velocity_accuracy.setText(
            fmt(data["vel_acc"], 2)
        )

        self.heading_accuracy.setText(
            fmt(data["hdg_acc"], 2)
        )

        self.timestamp.setText(
            "Last GPS update: " + data["timestamp"]
        )

        self.message.setText(
            "GPS FIX VALID" if data["valid"]
            else "WAITING FOR GPS FIX"
        )

        if self.csv_file:

            if self.csv_writer is None:

                self.csv_writer = csv.DictWriter(
                    self.csv_file,
                    fieldnames=list(data.keys())
                )

                self.csv_writer.writeheader()

            self.csv_writer.writerow(data)
            self.csv_file.flush()

    # ======================================
    # STATUS HANDLING
    # ======================================

    def update_status(self, status):

        self.connection_status.setText(status)

        if status == "CONNECTED" or status == "ACQUIRING GPS":

            self.connection_status.setStyleSheet(
                "color: #2ECC71; font-weight: bold;"
            )

        elif status == "ERROR":

            self.connection_status.setStyleSheet(
                "color: #E74C3C; font-weight: bold;"
            )

        else:

            self.connection_status.setStyleSheet(
                "color: #F39C12; font-weight: bold;"
            )

        if status == "DISCONNECTED":
            self.connect_button.setEnabled(True)
            self.disconnect_button.setEnabled(False)
            self.close_csv()

    def show_error(self, error):

        self.message.setText(
            "ERROR: " + error
        )

    # ======================================
    # STALE DATA DETECTION
    # ======================================

    def check_connection(self):

        if self.last_update is None:
            return

        age = time.monotonic() - self.last_update

        if age > 3:

            self.message.setText(
                "WARNING: GPS DATA NOT RECEIVED"
            )

            self.message.setStyleSheet(
                "color: #E74C3C;"
            )

        else:

            self.message.setStyleSheet(
                "color: #2ECC71;"
            )

    # ======================================
    # SHUTDOWN
    # ======================================

    def closeEvent(self, event):

        if self.worker and self.worker.isRunning():

            self.worker.stop()
            self.worker.wait(3000)

        self.close_csv()

        event.accept()


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = GPSDashboard()

    window.show()

    sys.exit(app.exec())
