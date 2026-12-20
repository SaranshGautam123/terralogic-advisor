# TerraLogic Advisor

TerraLogic Advisor is a Streamlit-based educational soil and crop advisory
prototype created as a Class 12 capstone project.

**Live app:** https://terralogic-advisor.streamlit.app

It brings together two separate analysis paths: crop recommendations from
numeric soil and climate measurements, and visual soil-type classification from
an RGB photograph. The photo classifier identifies soil class only; it does not
measure nutrients or other chemical or physical properties.

## Features

- **Soil and climate analysis:** uses N, P, K, temperature, humidity, pH, and
  rainfall inputs to recommend a crop with a Random Forest model and show a
  rule-based soil advisory.
- **Soil image identification:** classifies a soil photograph as Alluvial,
  Black, Clay, or Red using a MobileNetV2 image model.
- **Combined guidance:** displays the two outputs separately and compares the
  crop recommendation with general crop/soil suitability information.
- **Crop and soil lookup:** provides crop profiles, soil information, and
  dataset-observed numeric ranges for supported crops.

## How it works

```text
Soil test and climate values -> Crop model + rule-based advisory -> Crop guidance
Soil photograph              -> Image classifier                -> Visual soil class
Both results                 -> Separate, clearly labeled       -> Combined guidance
```

The numeric and image pipelines remain independent. Nutrient values such as
N, P, and K, pH, moisture, temperature, and rainfall must come from measured
data or user input, never from the photograph.

## Run locally

Run these commands from the repository root. The pinned dependencies include
machine-learning packages and may take time and disk space to install.

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app expects `crop_model.pkl`, `soil_mobilenetv2.keras`, and
`Crop_recommendation.csv` in the project root. These files are included in this
repository.

## Tests

The project uses standalone Python test scripts. From the repository root, run:

```bash
python test_advisory.py
python test_app_logic.py
python test_model.py
python test_image_model.py
python test_soil_image_advisory.py
```

The image and integrated workflow tests also need local sample images under
`data_soil/test/` with one subdirectory per soil class:
`Alluvial`, `Black`, `Clay`, and `Red`. Dataset folders are not tracked in this
repository.

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `app_logic.py` | Application workflows, crop lookup, and combined guidance |
| `advisory.py` | Numeric input validation and rule-based soil advisory |
| `soil_image_advisory.py` | Soil image preprocessing, classification, and soil profiles |
| `crop_model.pkl` | Trained numeric crop recommendation model |
| `soil_mobilenetv2.keras` | Trained RGB soil-type classification model |
| `Crop_recommendation.csv` | Crop training data and lookup statistics source |
| `test_*.py` | Regression and model verification scripts |
| `train_model.py`, `train_image_model.py` | Model training scripts |

## Limitations

This is an educational prototype, not a substitute for laboratory soil
testing, local agronomic advice, or professional agricultural services. The
soil score and management suggestions are rule-based, while model outputs are
predictions based on their training data. A displayed confidence value is not
a guarantee of real-world correctness. No performance or concurrent-user
capacity is claimed.

## License and data

No license is currently specified for this repository. Check the licenses and
attribution requirements for the datasets and model assets before redistributing
them, and add an appropriate repository license if reuse is intended.
