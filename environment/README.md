# Environment

This folder records the software and hardware used in the study.

| File | Content |
|---|---|
| `requirements_training.txt` | Main packages for the training notebooks. Use this file to install the environment. |
| `colab_packages_full.txt` | All packages in the Google Colab session, for reference only. Some entries can be installed only on Colab. |
| `colab_environment.json` | Hardware, versions, and settings of the training run |
| `raspberry_pi_environment.json` | Hardware, versions, and settings of the Raspberry Pi benchmark |
| [`../raspberry_pi/requirements.txt`](../raspberry_pi/requirements.txt) | Packages for the Raspberry Pi |

## Training

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install jupyter -r environment/requirements_training.txt
```

Run these commands from the main folder. A GPU is recommended. Results can differ slightly with other GPU types or package versions.

## Raspberry Pi

The start scripts in `raspberry_pi` install the packages automatically. To install them manually:

```bash
cd raspberry_pi
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
