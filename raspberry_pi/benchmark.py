#!/usr/bin/env python3
"""Benchmark TensorFlow Lite models on a Raspberry Pi 4B.

Measures latency, peak memory, temperature, and accuracy, and compares the
predictions with those obtained in Google Colab.

Usage:
    bash run_benchmark.sh                 # install packages if needed, then run
    python benchmark.py --runs 200 --threads 1 4

Output:
    raspi_results.csv                     # one row per model and thread count
    benchmark_logs/<time>/ and .zip       # every inference, prediction, and the environment
"""
import argparse
import csv
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

from common import (WARM_UP_RUNS, dequantize_output, describe_environment, device_name, find_models,
                    get_interpreter, peak_memory, quantize_input, vcgencmd)

TEST_DATA = "test_data.npz"
RESULT_FILE = "raspi_results.csv"


def benchmark_model(path, threads, runs, folder):
    """Measure one model. Runs in its own process so that the memory reading is clean."""
    Interpreter = get_interpreter()
    data = np.load(TEST_DATA)
    name = os.path.splitext(os.path.basename(path))[0]

    memory_before = peak_memory()
    start = time.perf_counter()
    model = Interpreter(model_path=path, num_threads=threads)
    model.allocate_tensors()
    load_ms = (time.perf_counter() - start) * 1000
    inp, out = model.get_input_details()[0], model.get_output_details()[0]

    # Memory is read after loading and one inference, before the test images are loaded.
    model.set_tensor(inp["index"], np.zeros(inp["shape"], inp["dtype"]))
    model.invoke()
    added_memory = peak_memory() - memory_before

    images = [quantize_input(x, inp) for x in data["X"]]
    for k in range(WARM_UP_RUNS):
        model.set_tensor(inp["index"], images[k % len(images)])
        model.invoke()

    temperature_start = vcgencmd("measure_temp")
    times = []
    predictions = np.zeros(len(images), int)
    probabilities = np.zeros((len(images), len(data["class_name"])))
    for r in range(max(runs, len(images))):
        k = r % len(images)
        # Latency includes copying the input, inference, and reading the output.
        start = time.perf_counter()
        model.set_tensor(inp["index"], images[k])
        model.invoke()
        output = model.get_tensor(out["index"])
        times.append((time.perf_counter() - start) * 1000)
        predictions[k] = int(np.argmax(output[0]))
        probabilities[k] = dequantize_output(output[0], out)
    times = np.array(times)
    labels, reference = data["y"], data[f"pred_{name}"]

    with open(f"{folder}/latency_{name}_threads{threads}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "image_id", "ms"])
        w.writerows((r + 1, int(data["id"][r % len(images)]), f"{t:.4f}") for r, t in enumerate(times))
    with open(f"{folder}/predictions_{name}_threads{threads}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "filename", "label", "prediction", "colab_prediction",
                    *[f"prob_{c}" for c in data["class_name"]]])
        w.writerows((int(data["id"][k]), str(data["filename"][k]), int(labels[k]), int(predictions[k]),
                     int(reference[k]), *[f"{p:.6f}" for p in probabilities[k]]) for k in range(len(images)))

    return {
        "model": name, "thread": threads, "n_inferences": len(times),
        "mean_ms": times.mean(), "SD_ms": times.std(ddof=1), "median_ms": np.median(times),
        "p95_ms": np.percentile(times, 95), "fps": 1000 / times.mean(), "load_ms": load_ms,
        "size_MB": os.path.getsize(path) / 1e6, "added_peak_RAM_MB": added_memory,
        "accuracy": float((predictions == labels).mean()), "n_test_images": len(images),
        "agreement_with_colab": float((predictions == reference).mean()),
        "temp_start": temperature_start, "temp_end": vcgencmd("measure_temp"),
        "throttled": vcgencmd("get_throttled"),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark TensorFlow Lite models on a Raspberry Pi 4B.")
    parser.add_argument("--runs", type=int, default=200, help="timed inferences per model (default: 200)")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="thread counts (default: 1 4)")
    parser.add_argument("--pause", type=int, default=20, help="seconds between models for cooling (default: 20)")
    parser.add_argument("--models", nargs="+", help="model files (default: all files in model/)")
    parser.add_argument("--single", help=argparse.SUPPRESS)
    parser.add_argument("--folder", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.single:
        print("RESULT" + json.dumps(benchmark_model(args.single, args.threads[0], args.runs, args.folder)))
        return

    models = args.models or find_models()
    if not models:
        sys.exit("No models found in model/. See README.md.")
    if not os.path.exists(TEST_DATA):
        sys.exit(f"{TEST_DATA} not found. See README.md.")

    folder = "benchmark_logs/" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(folder)

    def log(text):
        print(text, flush=True)
        with open(f"{folder}/log.txt", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")

    with open(f"{folder}/environment.json", "w", encoding="utf-8") as f:
        json.dump(describe_environment(vars(args), [TEST_DATA, *models]), f, indent=2)
    for script in ("benchmark.py", "common.py"):
        shutil.copy(script, folder)

    jobs = [(m, t) for m in models for t in args.threads]
    log(f"Device: {device_name()}")
    log(f"{len(models)} models, thread counts {args.threads}, {args.runs} runs each")
    rows = []
    for number, (path, threads) in enumerate(jobs, 1):
        process = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--single", path, "--threads", str(threads),
             "--runs", str(args.runs), "--folder", folder], capture_output=True, text=True)
        result = next((line[6:] for line in process.stdout.splitlines() if line.startswith("RESULT")), None)
        if result is None:
            log(f"[{number}/{len(jobs)}] FAILED {path}: {process.stderr.strip()[-400:]}")
            continue
        row = json.loads(result)
        rows.append(row)
        with open(f"{folder}/{RESULT_FILE}", "w", newline="") as f:      # updated after every model
            w = csv.DictWriter(f, row.keys())
            w.writeheader()
            w.writerows(rows)
        log(f"[{number}/{len(jobs)}] {row['model']:20s} threads={threads}  median {row['median_ms']:8.1f} ms  "
            f"memory {row['added_peak_RAM_MB']:6.1f} MiB  accuracy {row['accuracy']:.3f}  "
            f"agreement {row['agreement_with_colab']:.3f}  {row['temp_end']}")
        if number < len(jobs):
            time.sleep(args.pause)

    if not rows:
        sys.exit("No model could be measured.")
    shutil.copy(f"{folder}/{RESULT_FILE}", RESULT_FILE)
    log(f"Saved: {RESULT_FILE} and {folder}.zip")
    shutil.make_archive(folder, "zip", folder)


if __name__ == "__main__":
    main()
