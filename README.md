# TerraLogic Advisor

An educational Streamlit app for soil and crop guidance.

**Live app:** https://terralogic-advisor.streamlit.app

## What it does

TerraLogic Advisor has two separate analysis parts:

1. **Numeric soil and climate analysis** accepts N, P, K, temperature, humidity,
   pH, and rainfall values. A Random Forest model recommends a crop, while
   rule-based logic provides a soil advisory.
2. **Soil image identification** uses an RGB photo and a MobileNetV2 model to
   classify visual soil type as Alluvial, Black, Clay, or Red.

The app can show both results together as guidance. The image model identifies
soil type only; it does not determine nutrients, pH, or climate values.

## Architecture

```text
                         +----------------------+
                         |     Streamlit UI     |
                         |       app.py         |
                         +----------+-----------+
                                    |
                         +----------v-----------+
                         |    app_logic.py       |
                         +-----+-----------+----+
                               |           |
               Numeric analysis|           |Image analysis
                               |           |
                   +-----------v--+   +----v----------------+
                   | advisory.py |   | soil_image_advisory.py|
                   | crop_model  |   | soil_mobilenetv2.keras|
                   +-------------+   +----------------------+
                               \           /
                                \         /
                         +------v---------v------+
                         | Combined guidance     |
                         +-----------------------+
```

`app.py` collects inputs and displays results. `app_logic.py` coordinates the
workflows. The numeric and image pipelines remain independent; combined
guidance compares their outputs without deriving numeric soil measurements
from an image.
