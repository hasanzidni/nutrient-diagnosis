# Raspberry Pi 4B test

This folder contains the code for testing the TensorFlow Lite models on a Raspberry Pi 4B. It has two parts:

| Part | Purpose | Start with |
|---|---|---|
| Web app | Test images in the browser and view the predicted class, latency, and memory use | `bash start_app.sh` |
| Benchmark | Measure latency, peak memory, temperature, and accuracy with fixed settings | `bash run_benchmark.sh` |

## Hardware and software

- Raspberry Pi 4B with a heatsink and two fans, and a 27 W (5 A) power supply
- 64-bit Raspberry Pi OS (`uname -m` prints `aarch64`)
- Python 3.13, LiteRT (`ai-edge-litert`) 2.5.0, NumPy 2.6.0, and Pillow 13.0.0 (see `requirements.txt`)

The start scripts create a virtual environment in `.venv` and install the packages on the first run.

## Preparation

1. Run `Lettuce_CV_Quantization_Plan1.ipynb` from the main folder. It creates `raspi_package.zip`.
2. Copy this `raspberry_pi` folder to the Raspberry Pi.
3. Extract `raspi_package.zip` into this folder, so that it contains:

```text
raspberry_pi/
├── model/
│   ├── MobileNet_float32.tflite
│   ├── MobileNet_float16.tflite
│   ├── MobileNet_uint8.tflite
│   └── ...                          (same three formats for ResNet50 and VGG16)
└── test_data.npz                    (test images of the first fold and the Colab predictions)
```

The models and images are not stored in this repository because of their size and because the images belong to the original dataset. `model/SHA256SUMS.txt` lists the checksums of the models used in the study. Retrained models can have different checksums.

## Web app

```bash
bash start_app.sh
```

Open `http://localhost:8080` on the Raspberry Pi. To use the app from another computer on the same network, start it with:

```bash
bash start_app.sh --host 0.0.0.0
```

The app has no password. Use this option only on a trusted network, and stop the app with Ctrl+C after the test.

**Image test.** Select the models, upload PNG, JPG, WEBP, or BMP images, and press *Start test*. Images from the Lettuce NPK dataset are recognized by their checksum, and their label is filled in automatically. For other images, the label is taken from the folder name (`K`, `N`, `P`, or `FN`) when *Upload folder* is used. Images that were used to train the model are marked and do not count toward the accuracy.

**Benchmark.** Select the models and settings, and press *Start benchmark*. The app runs the same `benchmark.py` script as the command line and shows the results after each model.

## Benchmark

```bash
bash run_benchmark.sh
```

| Option | Default | Meaning |
|---|---|---|
| `--runs` | 200 | Timed inferences per model |
| `--threads` | 1 4 | Thread counts |
| `--pause` | 20 | Seconds between models for cooling |
| `--models` | all | Model files to test |

Measurement procedure:

1. Each model runs in a separate process on the CPU.
2. Memory use is the increase in peak resident memory after the model is loaded and run once, before the test images are loaded.
3. Ten warm-up runs are performed and not timed.
4. Latency is measured with a batch size of one. It includes copying the input, inference, and reading the output, but not image loading and resizing.
5. The predictions are compared with those obtained in Google Colab.

For results to be published, close the web app and other programs, and check that the `throttled` column is `0x0`.

## Output

| File | Content |
|---|---|
| `raspi_results.csv` | One row per model and thread count. The training notebook reads this file. |
| `benchmark_logs/<time>/` | Latency of every inference, predictions, class probabilities, environment, and log |
| `app_logs/<time>/` | Results per image and per model, latency of every run, input images, environment, and log |

Each log folder is also saved as a `.zip` file. In the result files, `added_peak_RAM_MB` is given in MiB (2²⁰ bytes) and `size_MB` in MB (10⁶ bytes).

## Files

| File | Content |
|---|---|
| `app.py`, `static/index.html` | Web app |
| `benchmark.py` | Benchmark |
| `common.py` | Functions shared by both parts |
| `start_app.sh`, `run_benchmark.sh`, `setup_env.sh` | Start scripts |
| `dataset_folds.csv` | Class, test fold, and checksums of the 208 dataset images |
