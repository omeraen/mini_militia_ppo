from pathlib import Path
import re
import struct
import subprocess
import sys
import time


DEVICE_NAME = 'ppo_phone'
EMULATOR_PORT = 5556
GRPC_PORT = 8556
BOOT_TIMEOUT = 240


def main():
    sdk = Path.home() / "Android/Sdk"
    adb = sdk / "platform-tools/adb"
    emulator = sdk / "emulator/emulator"
    for executable in (adb, emulator):
        if not executable.is_file():
            raise RuntimeError(f"Executable not found: {executable}")
    serial = f"emulator-{EMULATOR_PORT}"
    package = "com.appsomniacs.mmc"

    def run_adb(*command, check=True, timeout=15):
        result = subprocess.run([str(adb), "-s", serial, *command], capture_output=True, text=True, timeout=timeout)
        if check and (result.returncode or any(line.startswith("KO:") for line in result.stdout.splitlines())):
            raise RuntimeError(f"ADB {' '.join(command)}: {result.stderr.strip() or result.stdout.strip()}")
        return result

    def wait_for_screen(label, region, color, minimum=0.15):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            result = subprocess.run([str(adb), "-s", serial, "exec-out", "screencap"], capture_output=True, check=True, timeout=10)
            data = result.stdout
            if len(data) < 12:
                raise RuntimeError("Failed to capture the game screen")
            width, height, pixel_format = struct.unpack_from("<III", data)
            if pixel_format not in (1, 2):
                raise RuntimeError("Expected an RGBA/RGBX screen")
            if width <= height:
                time.sleep(0.25)
                continue
            offset = len(data) - width * height * 4
            if offset < 12:
                raise RuntimeError("Incomplete game frame")
            x0, y0, x1, y1 = region
            matched = 0
            total = 0
            for y in range(y0, y1, 4):
                for x in range(x0, x1, 4):
                    position = offset + (int(y * height / 720) * width + int(x * width / 1280)) * 4
                    red, green, blue = data[position:position + 3]
                    matched += color(red, green, blue)
                    total += 1
            if matched / total >= minimum:
                return width, height
            time.sleep(0.5)
        raise RuntimeError(f"Timed out waiting for screen: {label}")

    def tap(x, y, size):
        width, height = size
        time.sleep(2)
        run_adb("shell", "input", "tap", str(int(x * width / 1280)), str(int(y * height / 720)))

    devices = subprocess.run([str(adb), "devices"], capture_output=True, text=True, check=True).stdout
    existing = any(line.split() and line.split()[0] == serial for line in devices.splitlines())
    process = None
    if not existing:
        process = subprocess.Popen([
            str(emulator), "-avd", DEVICE_NAME, "-port", str(EMULATOR_PORT),
            "-skin", "720x1280", "-memory", "2560", "-grpc", str(GRPC_PORT), "-grpc-use-token",
            "-gpu", "swangle", "-no-snapshot",
        ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    deadline = time.monotonic() + BOOT_TIMEOUT
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Emulator exited with code {process.returncode}")
        boot = run_adb("shell", "getprop", "sys.boot_completed", check=False, timeout=5)
        if boot.returncode == 0 and boot.stdout.strip() == "1":
            ready = run_adb("shell", "pm", "path", "android", check=False, timeout=5)
            if ready.returncode == 0 and "package:" in ready.stdout:
                break
        time.sleep(1)
    else:
        raise RuntimeError(f"Android did not boot within {BOOT_TIMEOUT:g} seconds")

    run_adb("shell", "settings", "put", "system", "accelerometer_rotation", "0")
    run_adb("shell", "settings", "put", "system", "user_rotation", "1")
    for attempt in range(5):
        output = run_adb("emu", "sensor", "get", "acceleration").stdout
        match = re.search(r"acceleration\s*=\s*([^\r\n]+)", output)
        if not match:
            raise RuntimeError(f"Failed to read emulator orientation: {output.strip()}")
        x, y, _ = map(float, match.group(1).split(":"))
        if x > 8 and abs(y) < 1:
            break
        if attempt == 4:
            raise RuntimeError("Failed to rotate the virtual device to landscape")
        run_adb("emu", "rotate")
        time.sleep(0.5)

    installed = run_adb("shell", "pm", "path", package, check=False)
    if "package:" not in installed.stdout:
        raise RuntimeError(f"Game {package} is not installed")
    activity = run_adb("shell", "cmd", "package", "resolve-activity", "--brief", "-a", "android.intent.action.MAIN", "-c", "android.intent.category.LAUNCHER", package).stdout
    component = next((line.strip() for line in reversed(activity.splitlines()) if "/" in line and not line.startswith("Warning:")), None)
    if not component:
        raise RuntimeError(f"Game launcher activity not found: {activity.strip()}")
    run_adb("shell", "input", "keyevent", "KEYCODE_WAKEUP")
    run_adb("shell", "wm", "dismiss-keyguard")
    run_adb("shell", "am", "force-stop", package)
    launch = run_adb("shell", "am", "start", "-W", "-n", component, timeout=30)
    if "Status: ok" not in launch.stdout:
        raise RuntimeError(f"Failed to launch the game: {launch.stdout.strip()}")
    white = lambda red, green, blue: min(red, green, blue) > 220
    blue = lambda red, green, blue: blue > red + 20 and blue > green + 10 and red > 40
    pink = lambda red, green, blue: red > 120 and blue > 120 and green < 120
    size = wait_for_screen("Touch to Start", (510, 260, 755, 290), white, 0.15)
    tap(640, 275, size)
    size = wait_for_screen("main menu", (1190, 185, 1250, 250), white)
    tap(1080, 520, size)
    size = wait_for_screen("Play Local", (800, 375, 815, 390), blue, 0.8)
    tap(640, 360, size)
    size = wait_for_screen("Local Co-Op", (1090, 620, 1120, 675), blue)
    tap(1150, 650, size)
    size = wait_for_screen("Host", (910, 380, 955, 425), blue)
    tap(1080, 405, size)
    size = wait_for_screen("Continue", (640, 555, 665, 590), blue)
    tap(740, 575, size)
    wait_for_screen("Survival Co-Op start", (335, 30, 485, 41), pink, 0.8)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError):
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
