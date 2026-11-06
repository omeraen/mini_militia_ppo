import json

import cv2
import grpc
import numpy as np

from heart_count import DEVICE_NAME, REFERENCE_SIZE, EmulatorScreenshots


RECOGNIZE_EVERY_N_FRAMES = 3
FUEL_ROI = (330, 64, 493, 75)
FUEL_BORDER_ROIS = (
    (331, 58, 491, 64),
    (331, 75, 491, 81),
    (324, 64, 331, 75),
    (491, 64, 498, 75),
)
BLUE_HSV_LOWER = (100, 70, 70)
BLUE_HSV_UPPER = (135, 255, 255)


def _has_fuel_bar(reference: np.ndarray) -> bool:
    scores = []
    for index, (x0, y0, x1, y1) in enumerate(FUEL_BORDER_ROIS):
        border = reference[y0:y1, x0:x1].astype(np.int16)
        white = (
            (border.min(axis=2) >= 85)
            & (np.ptp(border, axis=2) <= 55)
        )
        axis = 1 if index < 2 else 0
        scores.append(float(white.mean(axis=axis).max()))
    return min(scores[:2]) >= 0.85 and max(scores[2:]) >= 0.85


def recognize_fuel(frame: np.ndarray) -> float | None:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError('Expected a nonempty BGR image with three channels')
    height, width = frame.shape[:2]
    if abs(width / height - 16 / 9) > 0.04:
        return None
    reference = cv2.resize(frame, REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
    if not _has_fuel_bar(reference):
        return None
    x0, y0, x1, y1 = FUEL_ROI
    roi = reference[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, BLUE_HSV_LOWER, BLUE_HSV_UPPER) > 0
    empty = (hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 45) & (hsv[:, :, 2] <= 220)
    if np.mean(blue | empty) < 0.9:
        return None
    filled = blue.mean(axis=0) >= 0.5
    positions = np.flatnonzero(filled)
    if not len(positions):
        return 0.0
    filled_width = int(positions[-1]) + 1
    if positions[0] > 2 or filled[:filled_width].mean() < 0.95:
        return None
    return round(filled_width / roi.shape[1], 3)


def main() -> int:
    client = None
    try:
        client = EmulatorScreenshots(DEVICE_NAME)
        for frame_number, encoded in enumerate(client.frames(), start=1):
            if frame_number % RECOGNIZE_EVERY_N_FRAMES:
                continue
            frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            fuel = recognize_fuel(frame)
            print(json.dumps({'fuel': fuel}), flush=True)
        return 0
    except KeyboardInterrupt:
        return 0
    except grpc.RpcError:
        return 1
    except (RuntimeError, OSError, ValueError, cv2.error):
        return 1
    finally:
        if client:
            client.close()


if __name__ == '__main__':
    raise SystemExit(main())
