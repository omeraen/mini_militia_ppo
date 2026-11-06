import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import time
import zipfile


DEVICE_NAME = 'ppo_phone'
ADB_PATH = Path.home() / 'Android/Sdk/platform-tools/adb'
PACKAGE_NAME = 'com.appsomniacs.mmc'
READ_INTERVAL_SECONDS = 0.2
LIBRARY_NAME = 'lib/arm64-v8a/libcocos2dcpp.so'
LIBRARY_SHA256 = '2ee486729d9fb12599c6b56070c935b7a24757463191ce725a28592aef8df401'
SCORE_KEEPER_INSTANCE_OFFSET = 0x13DC188


class GameMemoryUnavailable(RuntimeError):
    pass


def _adb(*args: str) -> bytes:
    result = subprocess.run([str(ADB_PATH), *args], capture_output=True, timeout=30)
    if result.returncode:
        detail = result.stderr.decode(errors='replace').strip() or result.stdout.decode(errors='replace').strip()
        raise RuntimeError(f'ADB {" ".join(args)}: {detail}')
    return result.stdout


def _device_serial() -> str:
    for line in _adb('devices').decode().splitlines()[1:]:
        fields = line.split()
        if len(fields) != 2 or fields[1] != 'device':
            continue
        serial = fields[0]
        if not serial.startswith('emulator-'):
            continue
        name = _adb('-s', serial, 'emu', 'avd', 'name').decode().splitlines()
        if name and name[0].strip() == DEVICE_NAME:
            return serial
    raise RuntimeError(f'Running emulator {DEVICE_NAME!r} was not found')


class KillCounter:
    def __init__(self):
        self.serial = _device_serial()
        if self.shell('id', '-u').strip() != '0':
            _adb('-s', self.serial, 'root')
            _adb('-s', self.serial, 'wait-for-device')
            if self.shell('id', '-u').strip() != '0':
                raise RuntimeError('Reading kills requires an emulator with adb root support')
        self.pid = None
        self.base = None
        self._apk_path = None
        self._apk_offset = None
        self._memory_failures = 0

    def shell(self, *args: str) -> str:
        return _adb('-s', self.serial, 'shell', *args).decode()

    def _running_pid(self) -> str | None:
        pids = self.shell(f'pidof {PACKAGE_NAME} || true').split()
        return pids[0] if pids else None

    def _library_base(self) -> int | None:
        paths = [
            line.removeprefix('package:').strip()
            for line in self.shell('pm', 'path', PACKAGE_NAME).splitlines()
        ]
        apk_path = next(
            (path for path in paths if path.endswith('/split_config.arm64_v8a.apk')),
            None,
        )
        if apk_path is None:
            raise RuntimeError('The arm64 game APK was not found')
        if apk_path != self._apk_path:
            apk_data = _adb('-s', self.serial, 'exec-out', 'cat', apk_path)
            with zipfile.ZipFile(io.BytesIO(apk_data)) as apk:
                info = apk.getinfo(LIBRARY_NAME)
                library = apk.read(info)
            if hashlib.sha256(library).hexdigest() != LIBRARY_SHA256:
                raise RuntimeError('Unsupported game library version; memory offsets must be recalibrated')
            name_length, extra_length = struct.unpack_from(
                '<HH', apk_data, info.header_offset + 26
            )
            self._apk_offset = info.header_offset + 30 + name_length + extra_length
            self._apk_path = apk_path
        for line in self.shell('cat', f'/proc/{self.pid}/maps').splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) != 6:
                continue
            if fields[5] == apk_path and int(fields[2], 16) == self._apk_offset:
                return int(fields[0].split('-')[0], 16)
        return None

    def read(self, address: int, size: int) -> bytes:
        try:
            data = _adb(
                '-s', self.serial, 'exec-out', 'dd',
                f'if=/proc/{self.pid}/mem', 'bs=1', f'skip={address}',
                f'count={size}', 'status=none',
            )
        except RuntimeError as error:
            raise GameMemoryUnavailable(str(error)) from error
        if len(data) != size:
            raise GameMemoryUnavailable(f'Incomplete game memory read at {address:#x}: {len(data)}/{size} bytes')
        return data

    def _pointer(self, address: int) -> int:
        return struct.unpack('<Q', self.read(address, 8))[0]

    def _player_id(self, address: int) -> bytes:
        data = self.read(address, 24)
        if data[0] & 1:
            length, pointer = struct.unpack_from('<QQ', data, 8)
            if length > 256 or not pointer:
                raise RuntimeError('Invalid player identifier in game memory')
            return self.read(pointer, length)
        length = data[0] >> 1
        if length > 22:
            raise RuntimeError('Invalid short player identifier in game memory')
        return data[1:1 + length]

    def read_kills(self) -> int | None:
        pid = self._running_pid()
        if pid is None:
            self.pid = None
            self.base = None
            self._memory_failures = 0
            return None
        if pid != self.pid:
            self.pid = pid
            self.base = None
            self._memory_failures = 0
        try:
            if self.base is None:
                self.base = self._library_base()
                if self.base is None:
                    return None
            result = self._read_current_kills()
        except RuntimeError as error:
            if self._running_pid() != pid:
                self.pid = None
                self.base = None
                self._memory_failures = 0
                return None
            if isinstance(error, GameMemoryUnavailable):
                self._memory_failures += 1
                if self._memory_failures < 5:
                    return None
            raise
        self._memory_failures = 0
        return result

    def _read_current_kills(self) -> int | None:
        instance = self._pointer(self.base + SCORE_KEEPER_INSTANCE_OFFSET)
        if not instance:
            return None
        player_id = self._player_id(instance + 0x40)
        dictionary = self._pointer(instance + 0x18)
        if not player_id or not dictionary:
            return None
        element = self._pointer(dictionary + 0x18)
        visited = set()
        while element:
            if element in visited or len(visited) >= 10000:
                raise RuntimeError('Invalid kills dictionary chain')
            visited.add(element)
            data = self.read(element, 0x128)
            key = data[:256].split(b'\0', 1)[0]
            if key == player_id:
                value = struct.unpack_from('<Q', data, 0x108)[0]
                if not value:
                    raise RuntimeError('Invalid kills value')
                kills = struct.unpack('<i', self.read(value + 0x18, 4))[0]
                if kills < 0:
                    raise RuntimeError('Invalid negative kills value')
                return kills
            element = struct.unpack_from('<Q', data, 0x120)[0]
        return 0


def main() -> int:
    try:
        counter = KillCounter()
        while True:
            print(json.dumps({'kills': counter.read_kills()}), flush=True)
            time.sleep(READ_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired,
            zipfile.BadZipFile, KeyError, struct.error):
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
