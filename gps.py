
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from pymavlink import mavutil

# ==========================================
# CONFIGURATION
# ==========================================

SERIAL_PORT = "/dev/cu.usbmodem11101"
BAUD_RATE = 115200

GPS_RATE_HZ = 5
HEARTBEAT_TIMEOUT = 15
GPS_TIMEOUT = 3

CSV_FILE = Path("gps_log.csv")

GPS_MESSAGES = ["GPS_RAW_INT", "GPS2_RAW"]

# ==========================================
# CONNECTION
# ==========================================

print(f"Connecting to Cube Orange+ at {SERIAL_PORT}")

vehicle = mavutil.mavlink_connection(
    SERIAL_PORT,
    baud=BAUD_RATE
)

heartbeat = vehicle.wait_heartbeat(
    timeout=HEARTBEAT_TIMEOUT
)

if heartbeat is None:
    vehicle.close()
    raise TimeoutError(
        "No heartbeat received. Check USB port and connection."
    )

print("Connected to Cube Orange+")
print("System ID:", vehicle.target_system)
print("Component ID:", vehicle.target_component)

# ==========================================
# REQUEST MESSAGE RATES
# ==========================================

def request_message_rate(message_name, rate_hz):

    message_id = getattr(
        mavutil.mavlink,
        f"MAVLINK_MSG_ID_{message_name}"
    )

    interval_us = int(1_000_000 / rate_hz)

    vehicle.mav.command_long_send(
        vehicle.target_system,
        vehicle.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
        0,
        message_id,
        interval_us,
        0, 0, 0, 0, 0
    )

    print(
        f"Requested {message_name}: {rate_hz} Hz"
    )


for message_name in GPS_MESSAGES:
    request_message_rate(
        message_name,
        GPS_RATE_HZ
    )

# ==========================================
# GPS HELPERS
# ==========================================

def scaled(value, divisor, invalid):
    if value is None or value == invalid:
        return None

    return value / divisor


def accuracy(msg, field):
    value = getattr(msg, field, None)

    if value is None or value == 0xFFFFFFFF:
        return None

    return value / 1000


def fix_description(fix_type):

    descriptions = {
        0: "No GPS",
        1: "No fix",
        2: "2D fix",
        3: "3D fix",
        4: "DGPS",
        5: "RTK float",
        6: "RTK fixed"
    }

    return descriptions.get(fix_type, "Unknown")


# ==========================================
# GPS DATA PROCESSING
# ==========================================

def process_gps(msg):

    message_type = msg.get_type()

    source = (
        "GPS1" if message_type == "GPS_RAW_INT"
        else "GPS2"
    )

    fix_type = msg.fix_type

    data = {
        "computer_timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "gps_source": source,

        "gps_timestamp_usec":
            getattr(msg, "time_usec", None),

        "fix_type": fix_type,

        "fix_description":
            fix_description(fix_type),

        "gps_valid": fix_type >= 2,

        "latitude":
            msg.lat / 1e7 if fix_type >= 2 else None,

        "longitude":
            msg.lon / 1e7 if fix_type >= 2 else None,

        "altitude_msl_m":
            msg.alt / 1000 if fix_type >= 2 else None,

        "altitude_ellipsoid_m":
            scaled(
                getattr(msg, "alt_ellipsoid", None),
                1000, None
            ),

        "satellites":
            None if msg.satellites_visible == 255
            else msg.satellites_visible,

        "ground_speed_mps":
            scaled(msg.vel, 100, 65535),

        "course_deg":
            scaled(msg.cog, 100, 65535),

        "hdop":
            scaled(msg.eph, 100, 65535),

        "vdop":
            scaled(msg.epv, 100, 65535),

        "horizontal_accuracy_m":
            accuracy(msg, "h_acc"),

        "vertical_accuracy_m":
            accuracy(msg, "v_acc"),

        "velocity_accuracy_mps":
            accuracy(msg, "vel_acc"),

        "heading_accuracy_deg":
            scaled(
                getattr(msg, "hdg_acc", None),
                100000, 0xFFFFFFFF
            ),

        "gps_yaw_deg":
            scaled(
                getattr(msg, "yaw", None),
                100, 65535
            )
    }

    return data


# ==========================================
# CSV LOGGING
# ==========================================

fieldnames = [
    "computer_timestamp_utc",
    "gps_source",
    "gps_timestamp_usec",
    "fix_type",
    "fix_description",
    "gps_valid",
    "latitude",
    "longitude",
    "altitude_msl_m",
    "altitude_ellipsoid_m",
    "satellites",
    "ground_speed_mps",
    "course_deg",
    "hdop",
    "vdop",
    "horizontal_accuracy_m",
    "vertical_accuracy_m",
    "velocity_accuracy_mps",
    "heading_accuracy_deg",
    "gps_yaw_deg"
]

csv_file = open(
    CSV_FILE,
    "w",
    newline=""
)

writer = csv.DictWriter(
    csv_file,
    fieldnames=fieldnames
)

writer.writeheader()

# ==========================================
# LIVE ACQUISITION
# ==========================================

last_seen = {
    "GPS1": None,
    "GPS2": None
}

last_status = 0

print("\nWaiting for GPS measurements...")

try:

    while True:

        msg = vehicle.recv_match(
            type=GPS_MESSAGES + ["COMMAND_ACK"],
            blocking=True,
            timeout=1
        )

        now = time.monotonic()

        if msg is None:

            for source, timestamp in last_seen.items():

                if (
                    timestamp is not None
                    and now - timestamp > GPS_TIMEOUT
                ):
                    print(
                        f"WARNING: {source} data is stale"
                    )

            continue

        if msg.get_type() == "COMMAND_ACK":

            if (
                msg.command ==
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL
            ):
                print(
                    "Message interval ACK:",
                    mavutil.mavlink.enums[
                        "MAV_RESULT"
                    ][msg.result].name
                    if msg.result in
                    mavutil.mavlink.enums["MAV_RESULT"]
                    else msg.result
                )

            continue

        data = process_gps(msg)

        source = data["gps_source"]

        last_seen[source] = now

        writer.writerow(data)
        csv_file.flush()

        print(json.dumps(data, indent=2))

except KeyboardInterrupt:

    print("\nStopping GPS acquisition...")

finally:

    csv_file.close()
    vehicle.close()

    print("GPS connection closed.")
    print(f"GPS log saved to: {CSV_FILE.resolve()}")
