#!/usr/bin/env python3
"""Web app for testing the lettuce models on a Raspberry Pi 4B.

Image test: upload images, choose models, and see the predicted class and latency.
Benchmark:  run benchmark.py from the browser and follow the results.

Usage:
    bash start_app.sh                     # open http://localhost:8080 on the Raspberry Pi
    bash start_app.sh --host 0.0.0.0      # also reachable from other devices on the network
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
from PIL import Image, ImageOps

from common import (CLASS_NAMES, WARM_UP_RUNS, dequantize_output, describe_environment, device_name,
                    find_models, get_interpreter, peak_memory, quantize_input, sha256, vcgencmd)

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS, UPLOADED_MODELS, IMAGES, LOGS = "model", "uploaded_models", "uploaded_images", "app_logs"
BENCHMARK_LOGS = "benchmark_logs"
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
MAX_UPLOAD = 400 * 1024 * 1024
MARGIN = 0.03                                   # same preprocessing as in the training notebook

LOCK = threading.RLock()
JOB = {"id": None, "kind": None, "status": "idle", "log": [], "images": [], "summary": [], "done": 0, "total": 0}
CONTROL = {"process": None, "stop": False}
KNOWN_IMAGES = {}


# ------------------------------------------------------------------ helpers
def write_log(text, folder=None):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {text}"
    print(line, flush=True)
    with LOCK:
        JOB["log"].append(line)
        if folder:
            with open(f"{folder}/log.txt", "a", encoding="utf-8") as f:
                f.write(line + "\n")


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def safe_name(name):
    name = re.sub(r"[^\w.() -]", "_", os.path.basename(name.replace("\\", "/"))).strip().lstrip(".-")
    return name[-120:] or "file"


def preprocess(path):
    """Remove a 3% margin, crop the center to a square, and resize to 224 x 224 pixels.

    Images that are already 224 x 224 pixels are used unchanged.
    """
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = image.size
    if (w, h) != (224, 224):
        image = image.crop((int(w * MARGIN), int(h * MARGIN), int(w * (1 - MARGIN)), int(h * (1 - MARGIN))))
        a, b = image.size
        s = min(a, b)
        left, top = (a - s) // 2, (b - s) // 2
        image = image.crop((left, top, left + s, top + s)).resize((224, 224), Image.BILINEAR)
    return np.asarray(image, np.uint8)


def load_known_images():
    """Map image checksums to the class and test fold listed in dataset_folds.csv."""
    known = {}
    try:
        with open("dataset_folds.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for key in ("sha256_file", "sha256_pixels"):
                    known[row[key]] = (row["class_name"], int(row["test_fold"]))
    except OSError:
        pass
    return known


def list_models():
    return [{"path": p, "name": os.path.basename(p)[:-7], "size_MB": round(os.path.getsize(p) / 1e6, 2),
             "uploaded": folder == UPLOADED_MODELS}
            for folder in (MODELS, UPLOADED_MODELS) for p in find_models(folder)]


def list_images():
    try:
        with open(f"{IMAGES}/index.json", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def save_images(images):
    with open(f"{IMAGES}/index.tmp", "w", encoding="utf-8") as f:
        json.dump(images, f, ensure_ascii=False, indent=1)
    os.replace(f"{IMAGES}/index.tmp", f"{IMAGES}/index.json")


def list_history():
    items = [{"kind": kind, "id": f[:-4]} for kind, folder in (("app", LOGS), ("benchmark", BENCHMARK_LOGS))
             if os.path.isdir(folder) for f in os.listdir(folder) if f.endswith(".zip")]
    return sorted(items, key=lambda x: x["id"], reverse=True)[:20]


# ------------------------------------------------------------------ image test
def worker(task_file):
    """Test one model in a separate process and print one JSON line per image."""
    with open(task_file, encoding="utf-8") as f:
        task = json.load(f)

    def send(**values):
        print("@@" + json.dumps(values), flush=True)

    Interpreter = get_interpreter()
    memory_before = peak_memory()
    start = time.perf_counter()
    model = Interpreter(model_path=task["model"], num_threads=task["threads"])
    model.allocate_tensors()
    load_ms = (time.perf_counter() - start) * 1000
    inp, out = model.get_input_details()[0], model.get_output_details()[0]
    if list(inp["shape"]) != [1, 224, 224, 3] or int(out["shape"][-1]) != len(CLASS_NAMES):
        sys.exit("This model does not fit: a 1 x 224 x 224 x 3 input and four output classes are required.")
    blank = np.zeros(inp["shape"], inp["dtype"])
    model.set_tensor(inp["index"], blank)
    model.invoke()
    memory = peak_memory() - memory_before
    for _ in range(WARM_UP_RUNS):
        model.set_tensor(inp["index"], blank)
        model.invoke()
    send(load_ms=load_ms, memory=memory)
    for image in task["images"]:
        x = quantize_input(preprocess(image["path"]), inp)
        times = []
        for _ in range(task["repeats"]):
            start = time.perf_counter()
            model.set_tensor(inp["index"], x)
            model.invoke()
            output = model.get_tensor(out["index"])
            times.append((time.perf_counter() - start) * 1000)
        send(image=image["file"], prob=[float(p) for p in dequantize_output(output[0], out)], ms=times)
    send(temp_end=vcgencmd("measure_temp"), throttled=vcgencmd("get_throttled"))


def test_model(model, images, threads, repeats, folder, timings):
    """Run the worker for one model and collect its results."""
    fold = re.search(r"_fold(\d+)$", model["name"])
    fold = int(fold.group(1)) if fold else 1             # the exported models belong to fold 1
    with open(f"{folder}/task.json", "w", encoding="utf-8") as f:
        json.dump({"model": model["path"], "threads": threads, "repeats": repeats, "images": images}, f)
    write_log(f"Model {model['name']} ({model['size_MB']} MB)", folder)
    info, all_times, n_labeled, n_correct = {}, [], 0, 0
    by_file = {i["file"]: i for i in images}
    with open(f"{folder}/errors_{model['name']}.txt", "w+", encoding="utf-8") as errors:
        process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", f"{folder}/task.json"],
                                   stdout=subprocess.PIPE, stderr=errors, text=True)
        CONTROL["process"] = process
        if CONTROL["stop"]:
            process.terminate()
        for line in process.stdout:
            if not line.startswith("@@"):
                continue
            result = json.loads(line[2:])
            if "image" not in result:
                info.update(result)
                continue
            image, prob, times = by_file[result["image"]], result["prob"], np.array(result["ms"])
            predicted = CLASS_NAMES[int(np.argmax(prob))]
            label = image["label"]
            role = "" if image["fold"] is None else ("test" if image["fold"] == fold else "training")
            row = {"model": model["name"], "image": image["file"], "label": label, "role": role,
                   "prediction": predicted, "correct": int(predicted == label) if label else "",
                   "confidence": round(max(prob), 4),
                   **{f"prob_{c}": round(p, 6) for c, p in zip(CLASS_NAMES, prob)},
                   "mean_ms": round(times.mean(), 3), "median_ms": round(float(np.median(times)), 3)}
            all_times += result["ms"]
            timings += [{"model": model["name"], "image": image["file"], "run": n + 1, "ms": round(t, 4)}
                        for n, t in enumerate(result["ms"])]
            if label and role != "training":             # training images do not count toward accuracy
                n_labeled += 1
                n_correct += row["correct"]
            with LOCK:
                JOB["images"].append(row)
                JOB["done"] += 1
            write_log(f"  {image['file']}: {predicted} ({max(prob):.1%}), {times.mean():.1f} ms", folder)
        code = process.wait()
        errors.seek(0)
        message = errors.read().strip()
    if code and not CONTROL["stop"]:
        write_log(f"FAILED {model['name']}: {message.splitlines()[-1] if message else f'exit code {code}'}", folder)
    if not message:
        os.remove(f"{folder}/errors_{model['name']}.txt")
    if all_times:
        t = np.array(all_times)
        with LOCK:
            JOB["summary"].append({
                "model": model["name"], "thread": threads, "n_inferences": len(t), "mean_ms": round(t.mean(), 3),
                "median_ms": round(float(np.median(t)), 3), "fps": round(1000 / t.mean(), 2),
                "size_MB": model["size_MB"], "added_peak_RAM_MB": round(info.get("memory", 0), 2),
                "accuracy": round(n_correct / n_labeled, 4) if n_labeled else "",
                "n_correct": n_correct, "n_labeled": n_labeled, "temp_end": info.get("temp_end", ""),
                "throttled": info.get("throttled", "")})
    return code == 0


def run_image_test(job_id, models, images, threads, repeats):
    folder, timings, complete = f"{LOGS}/{job_id}", [], True
    try:
        os.makedirs(f"{folder}/input_images")
        write_log(f"Image test: {len(models)} models, {len(images)} images, {threads} threads, {repeats} repeats", folder)
        for image in images:
            shutil.copy2(image["path"], f"{folder}/input_images/{image['file']}")
            pixels = hashlib.sha256(preprocess(image["path"]).tobytes()).hexdigest()
            known = KNOWN_IMAGES.get(image["sha256"]) or KNOWN_IMAGES.get(pixels)
            image["label"], image["fold"] = known or (image["label"], None)
        settings = {"threads": threads, "repeats": repeats, "warm_up_runs": WARM_UP_RUNS}
        with open(f"{folder}/environment.json", "w", encoding="utf-8") as f:
            json.dump(describe_environment(settings, [m["path"] for m in models]), f, indent=2)
        for model in models:
            if CONTROL["stop"]:
                break
            complete &= test_model(model, images, threads, repeats, folder, timings)
        write_csv(f"{folder}/results_per_image.csv", JOB["images"])
        write_csv(f"{folder}/results_per_model.csv", JOB["summary"])
        write_csv(f"{folder}/latency_all_runs.csv", timings)
        status = "stopped" if CONTROL["stop"] else "finished" if complete else "finished with errors"
        write_log(f"{status.capitalize()}. Logs: {folder}.zip", folder)
        shutil.make_archive(folder, "zip", folder)
    except Exception as e:                               # report any problem in the browser
        status = "failed"
        write_log(f"FAILED: {type(e).__name__}: {e}")
    with LOCK:
        JOB["status"] = status
        CONTROL["process"] = None


# ------------------------------------------------------------------ benchmark
def run_benchmark(models, threads, runs, pause):
    """Run benchmark.py, the same script that is used on the command line."""
    folder = None
    process = subprocess.Popen(
        [sys.executable, "benchmark.py", "--runs", str(runs), "--pause", str(pause), "--threads",
         *map(str, threads), "--models", *[m["path"] for m in models]],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    CONTROL["process"] = process
    for line in process.stdout:
        line = line.rstrip()
        write_log(line)
        progress = re.match(r"\[(\d+)/(\d+)\]", line)
        if progress:
            folder = f"{BENCHMARK_LOGS}/{max(d for d in os.listdir(BENCHMARK_LOGS) if not d.endswith('.zip'))}"
            with LOCK:
                JOB["done"] = int(progress.group(1))
                JOB["id"] = os.path.basename(folder)
                try:
                    with open(f"{folder}/raspi_results.csv", encoding="utf-8") as f:
                        JOB["summary"] = list(csv.DictReader(f))
                except OSError:
                    pass
    code = process.wait()
    with LOCK:
        JOB["status"] = "stopped" if CONTROL["stop"] else "failed" if code else "finished"
        CONTROL["process"] = None
    if CONTROL["stop"] and folder:
        shutil.make_archive(folder, "zip", folder)


# ------------------------------------------------------------------ web server
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, body, content_type="application/json; charset=utf-8", code=200, download=None):
        if not isinstance(body, bytes):
            body = (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def error(self, text, code=400):
        self.close_connection = True
        self.reply({"error": text}, code=code)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            with open(f"{BASE}/static/index.html", encoding="utf-8") as f:
                return self.reply(f.read(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self.reply({"device": device_name(), "temperature": vcgencmd("measure_temp"),
                               "throttled": vcgencmd("get_throttled"), "models": list_models(),
                               "images": list_images(), "history": list_history(),
                               "test_data": os.path.exists("test_data.npz")})
        if path == "/api/job":
            with LOCK:
                return self.reply({**JOB, "temperature": vcgencmd("measure_temp")})
        match = re.fullmatch(r"/thumbnail/([^/]+)", path)
        if match and match.group(1) in {i["file"] for i in list_images()}:
            image = ImageOps.exif_transpose(Image.open(f"{IMAGES}/{match.group(1)}")).convert("RGB")
            image.thumbnail((240, 240))
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=85)
            return self.reply(buffer.getvalue(), "image/jpeg")
        match = re.fullmatch(r"/logs/(app|benchmark)/(\d{8}_\d{6})\.zip", path)
        if match:
            file = f"{LOGS if match.group(1) == 'app' else BENCHMARK_LOGS}/{match.group(2)}.zip"
            if os.path.exists(file):
                with open(file, "rb") as f:
                    return self.reply(f.read(), "application/zip", download=f"{match.group(1)}_{match.group(2)}.zip")
        self.error("Not found", 404)

    def do_POST(self):
        url = urlsplit(self.path)
        size = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("X-Lettuce-App") != "1":     # blocks requests sent by other websites
            return self.error("Request rejected", 403)
        if size > MAX_UPLOAD:
            return self.error("The file is too large.", 413)
        with LOCK:
            busy = JOB["status"] == "running"
        if url.path == "/api/stop":
            self.rfile.read(size)
            with LOCK:
                CONTROL["stop"] = busy
                if busy and CONTROL["process"]:
                    stop_process(CONTROL["process"])
            return self.reply({"ok": True})
        if busy:
            return self.error("Wait until the current test has finished.", 409)
        if url.path == "/api/upload":
            return self.upload(parse_qs(url.query).get("name", [""])[0], size)
        try:
            data = json.loads(self.rfile.read(size) or b"{}")
            if url.path == "/api/clear":
                for image in list_images():
                    if os.path.exists(f"{IMAGES}/{image['file']}"):
                        os.remove(f"{IMAGES}/{image['file']}")
                save_images([])
                return self.reply({"ok": True})
            if url.path == "/api/test":
                return self.start_test(data)
            if url.path == "/api/benchmark":
                return self.start_benchmark(data)
        except (ValueError, TypeError):
            return self.error("Invalid settings")
        self.error("Not found", 404)

    def start_job(self, kind, total, target, *args):
        with LOCK:
            if JOB["status"] == "running":
                return self.error("Wait until the current test has finished.", 409)
            job_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            JOB.update(id=job_id, kind=kind, status="running", log=[], images=[], summary=[], done=0, total=total)
            CONTROL.update(process=None, stop=False)
        threading.Thread(target=target, args=(job_id, *args) if kind == "app" else args, daemon=True).start()
        self.reply({"ok": True})

    def start_test(self, data):
        models = [m for m in list_models() if m["path"] in data.get("models", [])]
        images = [{**i, "path": f"{IMAGES}/{i['file']}"} for i in list_images()]
        if not models:
            return self.error("Select at least one model.")
        if not images:
            return self.error("Upload at least one image.")
        threads, repeats = min(max(int(data["threads"]), 1), 4), min(max(int(data["repeats"]), 1), 500)
        self.start_job("app", len(models) * len(images), run_image_test, models, images, threads, repeats)

    def start_benchmark(self, data):
        models = [m for m in list_models() if m["path"] in data.get("models", []) and not m["uploaded"]]
        threads = [t for t in (1, 2, 3, 4) if t in data.get("threads", [])]
        if not os.path.exists("test_data.npz"):
            return self.error("test_data.npz not found. See README.md.")
        if not models or not threads:
            return self.error("Select at least one model from the model folder and one thread count.")
        runs, pause = min(max(int(data["runs"]), 1), 5000), min(max(int(data["pause"]), 0), 600)
        self.start_job("benchmark", len(models) * len(threads), run_benchmark, models, threads, runs, pause)

    def upload(self, original, size):
        name = safe_name(original)
        is_model = name.lower().endswith(".tflite")
        if not is_model and not name.lower().endswith(IMAGE_TYPES):
            return self.error(f"{name}: use PNG, JPG, WEBP, BMP, or .tflite files.")
        folder = UPLOADED_MODELS if is_model else IMAGES
        temporary = f"{folder}/.upload_{threading.get_ident()}"
        remaining = size
        with open(temporary, "wb") as f:
            while remaining:
                block = self.rfile.read(min(remaining, 1 << 20))
                if not block:
                    break
                f.write(block)
                remaining -= len(block)
        try:
            if remaining or not size:
                raise ValueError("the upload was interrupted or empty")
            if is_model:
                with open(temporary, "rb") as f:
                    if f.read(8)[4:] != b"TFL3":
                        raise ValueError("not a TensorFlow Lite model")
            else:
                preprocess(temporary)
        except Exception as e:
            os.remove(temporary)
            return self.error(f"{name}: cannot be read ({e})")
        digest = sha256(temporary)
        stem, extension = os.path.splitext(name)
        target = stem + extension.lower()
        with LOCK:
            images = list_images()
            if not is_model and any(i["sha256"] == digest and i["original"] == original for i in images):
                os.remove(temporary)                     # the same image was uploaded before
                return self.reply({"ok": True, "file": target, "model": False})
            if os.path.exists(f"{folder}/{target}") and sha256(f"{folder}/{target}") != digest or \
                    any(i["file"] == target for i in images):
                target = f"{stem}_{hashlib.sha256((original + digest).encode()).hexdigest()[:6]}{extension.lower()}"
            os.replace(temporary, f"{folder}/{target}")
            if not is_model:
                parents = [p.lstrip("-").upper() for p in original.replace("\\", "/").split("/")[:-1]]
                labels = {c.lstrip("-"): c for c in CLASS_NAMES}
                label = next((labels[p] for p in reversed(parents) if p in labels), "")
                images.append({"file": target, "original": original, "label": label, "sha256": digest})
                save_images(images)
        self.reply({"ok": True, "file": target, "model": is_model})


def stop_process(process):
    """Stop a test. The benchmark starts child processes, so its whole group is stopped."""
    try:
        if os.getpgid(process.pid) == process.pid:
            os.killpg(process.pid, 15)
        else:
            process.terminate()
    except ProcessLookupError:
        pass


def local_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return None


def main():
    parser = argparse.ArgumentParser(description="Web app for testing the lettuce models on a Raspberry Pi 4B.")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other devices on the network")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(BASE)
    if args.worker:
        return worker(args.worker)
    for folder in (MODELS, UPLOADED_MODELS, IMAGES, LOGS, BENCHMARK_LOGS):
        os.makedirs(folder, exist_ok=True)
    KNOWN_IMAGES.update(load_known_images())
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"\n  On this Raspberry Pi : http://localhost:{args.port}")
    if args.host == "0.0.0.0" and local_address():
        print(f"  On the same network  : http://{local_address()}:{args.port}   (no password, use a trusted network)")
    print("  Stop the app         : Ctrl+C\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("App stopped")


if __name__ == "__main__":
    main()
