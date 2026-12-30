"""Helper functions shared by the benchmark and the web app."""
import datetime
import glob
import hashlib
import os
import platform
import resource
import subprocess
import sys

import numpy as np

CLASS_NAMES = ["-K", "-N", "-P", "FN"]          # order of the model outputs
WARM_UP_RUNS = 10                               # not included in the timing


def get_interpreter():
    """Return the LiteRT interpreter class, or an older TensorFlow Lite equivalent."""
    for module in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            return __import__(module, fromlist=["Interpreter"]).Interpreter
        except ImportError:
            pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError:
        sys.exit("LiteRT is not installed. Run: pip install -r requirements.txt")


def read_text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read().strip("\x00\n ")
    except OSError:
        return ""


def run_command(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def vcgencmd(argument):
    """Query the Raspberry Pi firmware, for example 'measure_temp' or 'get_throttled'."""
    return run_command("vcgencmd", argument).split("=")[-1]


def peak_memory():
    """Peak resident memory of this process in MiB.

    VmHWM is used because ru_maxrss can inherit the peak of the parent process.
    """
    for line in read_text("/proc/self/status").splitlines():
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def quantize_input(image, details):
    """Convert one RGB image (0-255) to the input type of the model and add the batch axis."""
    x = image[None].astype(np.float32)
    if details["dtype"] == np.uint8:
        scale, zero_point = details["quantization"]
        x = np.clip(np.round(x / scale + zero_point), 0, 255).astype(np.uint8)
    return x


def dequantize_output(output, details):
    """Convert the model output to class probabilities."""
    y = output.astype(np.float32)
    if details["dtype"] == np.uint8:
        scale, zero_point = details["quantization"]
        y = (y - zero_point) * scale
    return y


def device_name():
    return read_text("/proc/device-tree/model") or platform.machine()


def describe_environment(settings, files):
    """Record the hardware, software, and file checksums of a run."""
    cpufreq = "/sys/devices/system/cpu/cpu0/cpufreq"
    return {
        "time": datetime.datetime.now().astimezone().isoformat(),
        "settings": settings,
        "device": device_name(),
        "os": read_text("/etc/os-release"),
        "kernel": platform.platform(),
        "python": sys.version,
        "cpu": run_command("lscpu"),
        "memory": read_text("/proc/meminfo")[:200],
        "cpu_governor": read_text(f"{cpufreq}/scaling_governor"),
        "cpu_max_frequency_kHz": read_text(f"{cpufreq}/scaling_max_freq"),
        "firmware": run_command("vcgencmd", "version"),
        "temperature_start": vcgencmd("measure_temp"),
        "load_average_start": os.getloadavg(),
        "python_packages": run_command(sys.executable, "-m", "pip", "freeze").splitlines(),
        "sha256": {f: sha256(f) for f in files},
    }


def find_models(folder="model"):
    return sorted(glob.glob(f"{folder}/*.tflite"))
