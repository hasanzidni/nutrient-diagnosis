# Lettuce Nutrient Deficiency Classification with Quantized CNNs

This repository contains the source code for a study on image-based classification of nutrient deficiencies in hydroponic lettuce. The study examines post-training quantization of convolutional neural networks (CNNs) for deployment on resource-constrained edge devices.

## Overview

Nutrient deficiencies in lettuce often produce visible changes in leaf color and form. The code in this repository trains image classifiers that assign a lettuce image to one of four nutritional classes and converts the trained models to formats suitable for on-device inference.

| Item | Description |
|---|---|
| Task | Four-class image classification |
| Classes | Nitrogen deficient (−N), phosphorus deficient (−P), potassium deficient (−K), and fully nutritional (FN) |
| Architectures | VGG16, MobileNet, and ResNet50 with ImageNet-pretrained backbones |
| Model formats | 32-bit floating point, 16-bit floating point, and 8-bit integer (TensorFlow Lite) |
| Target platform | Raspberry Pi 4B |

## Methodology

1. **Data preparation.** Images are cropped and resized to 224 × 224 pixels. Visually similar images are grouped so that they are never divided between training and test data.
2. **Evaluation protocol.** Models are evaluated with group-wise, stratified five-fold cross-validation.
3. **Augmentation.** Zoom, flip, and rotation are applied to training images only. Color is not altered because it carries diagnostic information.
4. **Class balancing.** Three strategies are implemented: uniform augmentation, class weighting, and class-specific augmentation.
5. **Transfer learning.** A classification head is trained on features extracted by a frozen backbone.
6. **Quantization.** Trained models are converted to TensorFlow Lite. Calibration for 8-bit conversion uses training images only.
7. **Export.** Models and test inputs are packaged for on-device evaluation.

## Repository contents

| File | Description |
|---|---|
| `Lettuce_CV_Quantization_Plan1.ipynb` | Cross-validation, quantization, and model export |
| `Lettuce_CV_Quantization_Plan2.ipynb` | Comparison of the three class-balancing strategies |
| `environment/` | Package versions and hardware details for training and testing |
| `raspberry_pi/` | Web app and benchmark for testing the models on a Raspberry Pi 4B |
| `Hydroponic_MobileNetV1_TFlite.ipynb` | Earlier version of the MobileNet experiment |
| `Hydroponic_Resnet50_TFlite.ipynb` | Earlier version of the ResNet50 experiment |
| `Hydroponic_VGG16_TFlite.ipynb` | Earlier version of the VGG16 experiment |
| `Hydroponic_VGG19_TFlite.ipynb` | Earlier version of the VGG19 experiment |

The two `Lettuce_CV_Quantization` notebooks contain the current implementation. They share the same code and differ only in the value of `PLAN`. The `Hydroponic` notebooks use a different evaluation protocol and are retained for reference.

## Dataset

The experiments use the publicly available [Lettuce NPK dataset](https://www.kaggle.com/datasets/baronn/lettuce-npk-dataset) on Kaggle. The images are not redistributed here. Please obtain them from the original source and follow its terms of use.

The notebooks expect one folder per class:

```text
FNNPK/
├── -K/
├── -N/
├── -P/
└── FN/
```

## Requirements

The notebooks were run on Google Colab with a T4 GPU. The main packages are Python 3.13, TensorFlow 2.22.0, Keras 3.15.1, and NumPy 2.4.6. The [`environment`](environment) folder contains the package lists and hardware details for training and for the Raspberry Pi.

Colab already includes the required packages. To run the notebooks on another computer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install jupyter -r environment/requirements_training.txt
```

Outside Colab, skip the Google Drive cell and set `IMG_DIR` and `OUT_DIR` to local folders.

## Usage

1. Download the dataset and place it in Google Drive using the folder structure shown above.
2. Open `Lettuce_CV_Quantization_Plan1.ipynb` in Google Colab and select a GPU runtime.
3. Set `IMG_DIR` to the dataset folder and `OUT_DIR` to a new output folder.
4. Run all cells.
5. Repeat the procedure with `Lettuce_CV_Quantization_Plan2.ipynb`, using the same `OUT_DIR`.

## Raspberry Pi test

The [`raspberry_pi`](raspberry_pi) folder contains a browser-based app for testing images and a benchmark for latency, memory use, and temperature. Copy the folder to the Raspberry Pi, add the models exported by the first notebook, and run:

```bash
bash start_app.sh        # web app
bash run_benchmark.sh    # benchmark
```

See [`raspberry_pi/README.md`](raspberry_pi/README.md) for the full instructions. The class and test fold of each dataset image are listed in `raspberry_pi/dataset_folds.csv`.

## Reproducibility

Random seeds, the number of epochs, and all other settings are fixed in the first code cell. Each run records its software environment, configuration, fold assignments, augmentation list, and file checksums in `OUT_DIR`. Minor numerical differences may occur between GPU types and software versions.

## Citation

A manuscript describing this work is in preparation. Until it is published, please cite this repository:

```bibtex
@misc{zidni_nutrient_diagnosis,
  author       = {Zidni, Hasan},
  title        = {Nutrient Diagnosis: Code and Experiment Logs},
  howpublished = {GitHub repository},
  url          = {https://github.com/hasanzidni/nutrient-diagnosis}
}
```

## Contact

Hasan Zidni  
Department of Electrical Engineering Education, Faculty of Engineering  
Universitas Negeri Yogyakarta, Indonesia  
Email: hasanzidni@uny.ac.id

For questions about the code or permission to reuse it, please contact the author.
