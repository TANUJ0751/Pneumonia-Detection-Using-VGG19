![Chest X-ray Study · Streamlit · TensorFlow](docs/assets/readme/hero.svg)

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp; · &nbsp;
  <a href="#experiments"><strong>Notebooks</strong></a> &nbsp; · &nbsp;
  <a href="app.py"><strong>Source</strong></a>
</p>

# Chest X-ray classification study

This project explores binary image classification with a Streamlit interface and separate VGG19 and ResNet50 experiments.

> [!IMPORTANT]
> **Educational use only.** The output is a model label for one image. Do not use it to diagnose or exclude disease.

## What the study contains

| Question | Start here |
| --- | --- |
| How are the two networks trained? | Compare the [VGG19](VGG19%20Trainer.ipynb) and [ResNet50](MainRESNET50.ipynb) notebooks. |
| What does the interface run? | [app.py](app.py) loads one downloaded Keras file and applies its own preprocessing. |
| Where can I inspect inference? | Follow the image preparation and prediction cells in [predictor.ipynb](predictor.ipynb). |

The interface uses a strict greater-than comparison. An output of exactly `0.5` takes the same code path as a lower value. This describes the software’s threshold only.

## From image to label

![JPG input → 224 × 224 pixels → Binary output](docs/assets/readme/workflow.svg)

[app.py](app.py) resizes the input to 224 × 224 pixels, adds a batch dimension and divides pixel values by 255. A value above 0.5 produces the app label **Pneumonia Detected**. Otherwise it displays **Normal**.

## Quickstart

Run these commands from the repository root on macOS or Linux. In PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt streamlit
```

### 2. Start the app

```bash
python -m streamlit run app.py
```

Streamlit is installed alongside the TensorFlow dependencies.

The app requests a model from Google Drive and writes `model.keras` in the current folder. Check for a successful load before uploading an image. The uploader accepts `.jpg`. The bundled [example](test_image.jpeg) has a `.jpeg` extension, so use a copy with a `.jpg` extension if the uploader rejects it.

## Experiments

Compare normalization, input dimensions and class order across the notebooks before attributing an output to a specific network. The interface loads one external artifact. Its identity and performance have not been independently verified against the notebooks.

Created by [Tanuj Jain](https://github.com/TANUJ0751).
