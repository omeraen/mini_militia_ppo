from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

import cv2
import grpc
import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


DEVICE_NAME = 'ppo_phone'
RECOGNIZE_EVERY_N_FRAMES = 3
REFERENCE_SIZE = (1280, 720)
COUNTER_ROI = (638, 30, 709, 55)

TEMPLATES_DIR = Path(__file__).resolve().parent / 'heart_count'
GLYPHS = {char: TEMPLATES_DIR / f'{char}.png' for char in '01234X'}


@dataclass(frozen=True)
class HeartCount:
    hearts: int | None
    score: float


def _normalize(mask: np.ndarray) -> np.ndarray:
    y, x = np.where(mask > 0)
    if not len(x):
        return np.zeros((32, 32), dtype=bool)
    crop = mask[y.min():y.max() + 1, x.min():x.max() + 1]
    return cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA) > 127


@lru_cache(maxsize=1)
def _templates() -> dict[str, tuple[np.ndarray, ...]]:
    templates = {}
    for char, path in GLYPHS.items():
        alpha = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if alpha is None:
            raise RuntimeError(f'Cannot read glyph template: {path}')
        variants = []
        for size in (21, 22, 23, 24, 25, 26, 32):
            resized = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)
            for threshold in (100, 127, 160, 190, 220):
                variants.append(_normalize(np.uint8(resized > threshold) * 255))
        templates[char] = tuple(variants)
    return templates


def _similarity(mask: np.ndarray, variants: tuple[np.ndarray, ...]) -> float:
    return max(
        float(np.count_nonzero(mask & template))
        / float(max(1, np.count_nonzero(mask | template)))
        for template in variants
    )


def recognize_hearts(frame: np.ndarray) -> HeartCount:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError('Expected a nonempty BGR image with three channels')
    height, width = frame.shape[:2]
    if abs(width / height - 16 / 9) > 0.04:
        return HeartCount(None, 0.0)
    reference = cv2.resize(frame, REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = COUNTER_ROI
    roi = reference[y0:y1, x0:x1]
    mask = np.uint8(
        (roi.min(axis=2) >= 225)
        & (roi.max(axis=2).astype(int) - roi.min(axis=2) < 25)
    ) * 255
    projection = np.r_[False, np.any(mask > 0, axis=0), False].astype(int)
    starts = np.flatnonzero(np.diff(projection) == 1)
    ends = np.flatnonzero(np.diff(projection) == -1)
    parts = [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= 3]
    if len(parts) != 2:
        return HeartCount(None, 0.0)
    (a, b), (c, d) = parts
    if not (2 <= a <= 15 and 26 <= c <= 50 and 1 <= c - b <= 18):
        return HeartCount(None, 0.0)
    templates = _templates()
    sign_score = _similarity(_normalize(mask[:, a:b]), templates['X'])
    if sign_score < 0.8:
        return HeartCount(None, round(sign_score, 3))
    digit = _normalize(mask[:, c:d])
    matches = sorted(
        ((_similarity(digit, templates[str(value)]), value) for value in range(5)),
        reverse=True,
    )
    (best_score, value), (second_score, _) = matches[:2]
    score = round(min(sign_score, best_score), 3)
    if best_score < 0.82 or best_score - second_score < 0.06:
        return HeartCount(None, score)
    return HeartCount(value, score)


def _emulator_config(avd: str) -> dict[str, str]:
    runtime = Path(os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}'))
    directories = (runtime / 'avd/running', Path.home() / '.android/avd/running')
    paths = [path for directory in directories for path in directory.glob('pid_*.ini')]
    for path in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True):
        config = dict(
            line.split('=', 1) for line in path.read_text().splitlines() if '=' in line
        )
        if config.get('avd.id') != avd:
            continue
        try:
            os.kill(int(path.stem.removeprefix('pid_')), 0)
        except ProcessLookupError:
            continue
        if config.get('grpc.port'):
            return config
    raise RuntimeError(f'Running emulator {avd!r} with gRPC was not found')


class EmulatorScreenshots:
    def __init__(self, avd: str = DEVICE_NAME):
        config = _emulator_config(avd)
        address = f"127.0.0.1:{int(config['grpc.port'])}"
        token = config.get('grpc.token', '').strip()
        self.metadata = (('authorization', f'Bearer {token}'),) if token else ()
        self.channel = grpc.insecure_channel(
            address, options=[('grpc.max_receive_message_length', 64 * 1024 * 1024)]
        )
        schema = descriptor_pb2.FileDescriptorProto(name='heart_count_image.proto')
        message = schema.message_type.add(name='Image')
        message.field.add(name='image', number=4, type=12, label=1)
        pool = descriptor_pool.DescriptorPool()
        pool.Add(schema)
        image_type = message_factory.GetMessageClass(pool.FindMessageTypeByName('Image'))
        self._stream = self.channel.unary_stream(
            '/android.emulation.control.EmulatorController/streamScreenshot',
            response_deserializer=image_type.FromString,
        )

    def frames(self) -> Iterator[bytes]:
        for response in self._stream(b'', metadata=self.metadata):
            if response.image:
                yield response.image

    def close(self) -> None:
        self.channel.close()


def main() -> int:
    client = None
    try:
        client = EmulatorScreenshots(DEVICE_NAME)
        for frame_number, encoded in enumerate(client.frames(), start=1):
            if frame_number % RECOGNIZE_EVERY_N_FRAMES:
                continue
            frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            result = recognize_hearts(frame)
            print(json.dumps(asdict(result)), flush=True)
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
