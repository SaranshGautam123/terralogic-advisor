"""
app_logic.py
============
TerraLogic Advisor — Unified Application Logic Layer (Stage 4.4)

Orchestrates the two independent ML pipelines and exposes a single
application-facing entrypoint, run_terralogic_advisory().

PIPELINE SEPARATION
-------------------
    Numeric pipeline : tabular soil/climate measurements (N, P, K, temperature,
                       humidity, pH, rainfall) -> RandomForest crop model
                       + rule-based advisory engine (advisory.py).

    Image pipeline   : RGB soil photograph -> MobileNetV2 soil-type classifier
                       (soil_image_advisory.py).

The two pipelines are never merged into a single prediction. The combined
workflow simply presents both results side by side and cross-references the
recommended crop against crops known to suit the visually identified soil type.

SCIENTIFIC BOUNDARY
-------------------
An RGB photograph identifies *visual soil morphology only*. It does NOT measure
N, P, K, pH, moisture, temperature, humidity, or rainfall. Quantitative nutrient
values require a laboratory soil test.
"""

import os
import sys
import pathlib

import joblib
import numpy as np
import pandas as pd

from advisory import validate_soil_inputs, get_soil_advisory, ph_analysis
from soil_image_advisory import predict_soil_image, get_soil_type_advisory, SOIL_CLASSES


# -----------------------------
# Module-level paths & constants
# -----------------------------

_PROJECT_ROOT = pathlib.Path(__file__).parent.resolve()
_CROP_MODEL_PATH = _PROJECT_ROOT / "crop_model.pkl"
_CROP_DATA_PATH = _PROJECT_ROOT / "Crop_recommendation.csv"

_CACHED_CROP_MODEL = None
_CACHED_CROP_STATS = None


NUMERIC_INPUT_KEYS = ("N", "P", "K", "temperature", "humidity", "ph", "rainfall")
_CLIMATE_KEYS = ("temperature", "humidity", "rainfall")
_NUTRIENT_KEYS = ("N", "P", "K", "ph")
_FEATURE_UNITS = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "ph": "pH",
    "temperature": "°C",
    "humidity": "%",
    "rainfall": "mm",
}


SOIL_CROP_AFFINITY = {
    "Alluvial": ["Rice", "Wheat", "Sugarcane", "Cotton", "Maize", "Jute", "Oilseeds", "Vegetables"],
    "Black": ["Cotton", "Sorghum", "Wheat", "Chickpea", "Linseed", "Castor", "Sunflower"],
    "Clay": ["Rice", "Wheat", "Sugarcane", "Jute", "Broccoli", "Cabbage"],
    "Red": ["Groundnut", "Cotton", "Wheat", "Rice", "Millets", "Pulses", "Tobacco", "Potato"],
}


BOUNDARY_NOTE = (
    "The soil image identifies visual soil morphology only. It does not measure "
    "N, P, K, pH, moisture, temperature, or rainfall. Always use laboratory soil "
    "tests for quantitative nutrient data."
)


# -----------------------------
# Reverse lookup crop profiles
# -----------------------------
# General agronomic profiles for all 22 crops supported by crop_model.pkl.
# Quantitative nutrient and climate ranges are NOT hardcoded here; they are
# computed directly from Crop_recommendation.csv at runtime.

CROP_PROFILES = {
    "apple": {
        "suitable_soil_types": ["Alluvial"],
        "soil_preferences": (
            "Deep, fertile, well-drained loamy or alluvial-loam soil rich in organic "
            "matter; avoid waterlogged heavy clay."
        ),
        "growing_season": "Perennial (temperate orchard; autumn harvest)",
        "management_tips": [
            "Ensure good internal drainage to protect roots from standing water.",
            "Maintain organic matter through compost or mulch around tree basins.",
            "Conduct periodic soil tests before applying phosphorus or potassium.",
        ],
    },
    "banana": {
        "suitable_soil_types": ["Alluvial", "Clay"],
        "soil_preferences": (
            "Deep, rich, well-drained alluvial or fertile clay-loam soil with good "
            "moisture-holding capacity and high organic matter."
        ),
        "growing_season": "Perennial / Year-round tropical crop (11-14 month cycle)",
        "management_tips": [
            "Provide drainage channels in heavy soils to prevent root rot.",
            "Supplement nitrogen and potassium in split doses based on soil testing.",
            "Maintain soil moisture with mulching during dry periods.",
        ],
    },
    "blackgram": {
        "suitable_soil_types": ["Black", "Alluvial", "Red"],
        "soil_preferences": (
            "Well-drained black (regur), loamy alluvial, or red loamy soils; "
            "sensitive to waterlogging and high salinity."
        ),
        "growing_season": "Kharif & Rabi (region-dependent short-duration pulse)",
        "management_tips": [
            "Avoid poorly drained fields where standing water damages seedlings.",
            "Inoculate seeds with Rhizobium to support biological nitrogen fixation.",
            "Apply phosphorus based on soil test levels to support root nodulation.",
        ],
    },
    "chickpea": {
        "suitable_soil_types": ["Black", "Alluvial"],
        "soil_preferences": (
            "Well-drained black (regur) or sandy-loam alluvial soils with good aeration; "
            "tolerates slightly neutral-to-alkaline conditions."
        ),
        "growing_season": "Rabi (cool-season winter pulse)",
        "management_tips": [
            "Ensure loose seedbed aeration and avoid excess irrigation.",
            "Use residual soil moisture efficiently in black cotton soils.",
            "Test soil phosphorus and sulphur before sowing.",
        ],
    },
    "coconut": {
        "suitable_soil_types": ["Alluvial", "Red"],
        "soil_preferences": (
            "Deep, porous, well-drained coastal sandy-loam, alluvial, or red/lateritic "
            "soils capable of supporting deep root spread."
        ),
        "growing_season": "Perennial (tropical plantation crop)",
        "management_tips": [
            "Maintain organic mulch in basins to conserve moisture and build humus.",
            "Ensure adequate drainage during heavy monsoon rains.",
            "Test soil potassium and magnesium periodically for palm nutrition.",
        ],
    },
    "coffee": {
        "suitable_soil_types": ["Red"],
        "soil_preferences": (
            "Deep, friable, well-drained red/lateritic or forest-loam soil rich in "
            "humus and slightly acidic in reaction."
        ),
        "growing_season": "Perennial (shade-grown hill plantation crop)",
        "management_tips": [
            "Grow under regulated shade trees and preserve leaf-litter mulch.",
            "Prevent soil erosion on sloped plantations with contour bunding.",
            "Apply agricultural lime only if lab tests indicate excessive acidity.",
        ],
    },
    "cotton": {
        "suitable_soil_types": ["Black", "Alluvial", "Red"],
        "soil_preferences": (
            "Deep black (regur) soil with strong moisture retention; also grows well "
            "in fertile alluvial and well-drained red loamy soils."
        ),
        "growing_season": "Kharif (warm-season fibre crop)",
        "management_tips": [
            "Till black soil only at workable moisture to avoid clodding and compaction.",
            "Use ridges/furrows for drainage during heavy rainfall.",
            "Balance nitrogen application with soil-test P and K recommendations.",
        ],
    },
    "grapes": {
        "suitable_soil_types": ["Red", "Black", "Alluvial"],
        "soil_preferences": (
            "Well-drained sandy-loam, red-loam, or light-to-medium black soils; "
            "heavy poorly drained clay should be avoided."
        ),
        "growing_season": "Perennial (seasonally pruned vine crop)",
        "management_tips": [
            "Ensure rapid subsurface drainage to prevent root hypoxia.",
            "Add well-decomposed farmyard manure to improve soil structure.",
            "Check soil pH and salinity through laboratory analysis before planting.",
        ],
    },
    "jute": {
        "suitable_soil_types": ["Alluvial", "Clay"],
        "soil_preferences": (
            "Rich, moist alluvial or clay-loam soils of river deltas and floodplains "
            "that retain moisture without prolonged stagnation."
        ),
        "growing_season": "Kharif (pre-monsoon to monsoon fibre crop)",
        "management_tips": [
            "Prepare a fine tilth seedbed prior to pre-monsoon showers.",
            "Provide surface drainage during early growth stages.",
            "Rotate with pulses or rice to maintain soil organic fertility.",
        ],
    },
    "kidneybeans": {
        "suitable_soil_types": ["Alluvial", "Red"],
        "soil_preferences": (
            "Well-drained loamy, alluvial, or light red soil rich in organic matter; "
            "sensitive to waterlogging and strong acidity."
        ),
        "growing_season": "Kharif / Cool-temperate season (rajma)",
        "management_tips": [
            "Avoid heavy waterlogged clay and saline patches.",
            "Incorporate compost before sowing to improve soil tilth.",
            "Monitor soil pH and correct excess acidity if confirmed by testing.",
        ],
    },
    "lentil": {
        "suitable_soil_types": ["Alluvial", "Black"],
        "soil_preferences": (
            "Well-drained alluvial loam or light-to-medium black soil; does not "
            "tolerate standing water or heavy poorly aerated clay."
        ),
        "growing_season": "Rabi (cool-season winter pulse)",
        "management_tips": [
            "Sow in well-drained fields with residual moisture.",
            "Avoid over-irrigation to reduce root disease risk.",
            "Use seed inoculation and soil-tested phosphorus management.",
        ],
    },
    "maize": {
        "suitable_soil_types": ["Alluvial", "Red", "Black"],
        "soil_preferences": (
            "Deep, fertile, well-drained alluvial or loamy soils rich in organic "
            "matter; also succeeds on well-drained red and black soils."
        ),
        "growing_season": "Kharif (primary); also Rabi and Spring where irrigated",
        "management_tips": [
            "Provide proper field drainage as maize is sensitive to waterlogging.",
            "Apply nitrogen in split doses aligned with vegetative growth stages.",
            "Add organic compost to sustain soil structure across rotations.",
        ],
    },
    "mango": {
        "suitable_soil_types": ["Alluvial", "Red"],
        "soil_preferences": (
            "Deep, well-drained alluvial or red loamy soils allowing deep taproot "
            "development; avoid shallow rocky or waterlogged clay soils."
        ),
        "growing_season": "Perennial (summer fruiting orchard crop)",
        "management_tips": [
            "Choose sites with a deep water table and good drainage.",
            "Enrich planting pits with organic compost and maintain basin mulch.",
            "Avoid excessive nitrogen during flowering to prevent vegetative flushing.",
        ],
    },
    "mothbeans": {
        "suitable_soil_types": ["Red", "Alluvial"],
        "soil_preferences": (
            "Light, well-drained sandy-loam, red, or dry alluvial soils; drought-hardy "
            "and well suited to arid and semi-arid regions."
        ),
        "growing_season": "Kharif (arid / semi-arid pulse)",
        "management_tips": [
            "Grow on light textured soils where water drains quickly.",
            "Use minimal tillage to conserve limited soil moisture.",
            "Include in dryland crop rotations to help reduce wind erosion.",
        ],
    },
    "mungbean": {
        "suitable_soil_types": ["Alluvial", "Red", "Black"],
        "soil_preferences": (
            "Well-drained loamy alluvial, red, or medium black soils; sensitive to "
            "salinity and stagnant water."
        ),
        "growing_season": "Kharif & Zaid / Summer (short-duration pulse)",
        "management_tips": [
            "Use raised beds or good drainage in monsoon plantings.",
            "Inoculate seed with Rhizobium culture for better nodulation.",
            "Follow soil-test phosphorus guidance rather than guessing fertilizer rates.",
        ],
    },
    "muskmelon": {
        "suitable_soil_types": ["Alluvial", "Red"],
        "soil_preferences": (
            "Well-drained sandy-loam or river-bed alluvial soil rich in organic matter; "
            "prefers warm weather and loose aeration."
        ),
        "growing_season": "Zaid / Summer",
        "management_tips": [
            "Incorporate well-rotted compost into planting beds before sowing.",
            "Avoid waterlogging around vines to reduce fungal leaf and root issues.",
            "Use drip irrigation or controlled furrow watering during fruit set.",
        ],
    },
    "orange": {
        "suitable_soil_types": ["Alluvial", "Red", "Black"],
        "soil_preferences": (
            "Deep, well-drained alluvial loam, red loam, or light well-drained black "
            "soil; citrus roots are sensitive to high water tables."
        ),
        "growing_season": "Perennial (citrus orchard crop)",
        "management_tips": [
            "Avoid soils with hardpan layers or stagnant subsoil moisture.",
            "Maintain organic matter and check micronutrient status via soil tests.",
            "Use drip irrigation in dry seasons to avoid moisture stress.",
        ],
    },
    "papaya": {
        "suitable_soil_types": ["Alluvial", "Red"],
        "soil_preferences": (
            "Rich, well-drained alluvial or sandy-loam soil; extremely sensitive to "
            "waterlogging and root rot in heavy clay."
        ),
        "growing_season": "Perennial / Year-round tropical fruit",
        "management_tips": [
            "Plant on raised mounds or beds in areas with heavy rainfall.",
            "Incorporate organic compost and maintain steady, non-stagnant moisture.",
            "Avoid low-lying fields prone to monsoon flooding.",
        ],
    },
    "pigeonpeas": {
        "suitable_soil_types": ["Black", "Red", "Alluvial"],
        "soil_preferences": (
            "Well-drained black, red, or alluvial loamy soils; deep taproot tolerates "
            "dry spells if fields do not waterlog."
        ),
        "growing_season": "Kharif (long-duration pulse / tur / arhar)",
        "management_tips": [
            "Ensure ridge planting or good drainage during heavy monsoon rains.",
            "Rotate with cereals like maize or cotton to break pest cycles.",
            "Use lab soil tests to guide basal phosphorus and sulphur application.",
        ],
    },
    "pomegranate": {
        "suitable_soil_types": ["Black", "Red", "Alluvial"],
        "soil_preferences": (
            "Deep loamy, alluvial, medium red, or light well-drained black soil; "
            "tolerates mildly calcareous conditions when drained."
        ),
        "growing_season": "Perennial (semi-arid fruit orchard)",
        "management_tips": [
            "Avoid heavy waterlogged clay that causes root decay.",
            "Mulch tree basins to moderate soil temperature and moisture.",
            "Regulate irrigation evenly to reduce fruit cracking.",
        ],
    },
    "rice": {
        "suitable_soil_types": ["Alluvial", "Clay", "Red"],
        "soil_preferences": (
            "Clayey or clay-loam alluvial soils that hold standing water with low "
            "percolation loss; also grown in irrigated clay and red soils."
        ),
        "growing_season": "Kharif (primary monsoon crop); also Rabi where irrigated",
        "management_tips": [
            "Level fields carefully for uniform water distribution.",
            "Incorporate green manure or compost before puddling to sustain soil health.",
            "Split nitrogen applications and follow soil-test P, K, and zinc advice.",
        ],
    },
    "watermelon": {
        "suitable_soil_types": ["Alluvial", "Red"],
        "soil_preferences": (
            "Warm, well-drained sandy-loam, river-bed alluvial, or light red soil; "
            "avoid cold, wet, heavy clay."
        ),
        "growing_season": "Zaid / Summer",
        "management_tips": [
            "Prepare loose, well-aerated beds enriched with compost.",
            "Mulch beds to preserve moisture and keep developing fruit clean.",
            "Reduce heavy irrigation near harvest maturity for better fruit quality.",
        ],
    },
}


# -----------------------------
# Crop model loading (cached)
# -----------------------------

def load_crop_model(model_path=None):
    """
    Load (and cache) the RandomForest crop recommendation model.

    Parameters
    ----------
    model_path : str or pathlib.Path or None
        Override path to crop_model.pkl.  Defaults to project root.

    Returns
    -------
    sklearn estimator

    Raises
    ------
    FileNotFoundError  : model file missing
    RuntimeError       : joblib load failed
    """
    global _CACHED_CROP_MODEL

    if _CACHED_CROP_MODEL is not None:
        return _CACHED_CROP_MODEL

    path = pathlib.Path(model_path) if model_path else _CROP_MODEL_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Crop model not found at: {path}\n"
            "Run train_model.py to generate crop_model.pkl."
        )

    try:
        _CACHED_CROP_MODEL = joblib.load(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to load crop model from '{path}': {exc}") from exc

    return _CACHED_CROP_MODEL


# -----------------------------
# Numeric pipeline
# -----------------------------

def analyze_numeric_inputs(
    N,
    P,
    K,
    temperature,
    humidity,
    ph,
    rainfall,
    crop_model_path=None,
):
    """
    Run the full numeric soil/crop pipeline.

    Validates inputs, predicts the recommended crop via the RandomForest,
    and generates a structured soil advisory report.

    Parameters
    ----------
    N, P, K : float  — Nitrogen, Phosphorus, Potassium (kg/ha)
    temperature : float  — °C
    humidity    : float  — % relative humidity
    ph          : float  — soil pH 0–14
    rainfall    : float  — mm
    crop_model_path : str or None  — override crop model path

    Returns
    -------
    dict with keys:
        status              (str)  : "success" or "error"
        error               (str or None)
        recommended_crop    (str or None)
        crop_probabilities  (dict or None) : {crop: probability}
        top_crops           (list) : top-5 crops by probability
        soil_advisory       (dict or None) : full advisory report
    """
    try:
        validate_soil_inputs(N, P, K, temperature, humidity, ph, rainfall)

    except (TypeError, ValueError) as exc:
        return {
            "status": "error",
            "error": str(exc),
            "recommended_crop": None,
            "crop_probabilities": None,
            "top_crops": [],
            "soil_advisory": None,
        }

    try:
        model = load_crop_model(crop_model_path)

        features = pd.DataFrame(
            [[N, P, K, temperature, humidity, ph, rainfall]],
            columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
        )

        predicted_crop = model.predict(features)[0]
        proba = model.predict_proba(features)[0]
        classes = model.classes_

        crop_probabilities = {
            str(cls): float(p) for cls, p in zip(classes, proba)
        }

        top_crops = sorted(
            crop_probabilities, key=crop_probabilities.get, reverse=True
        )[:5]

    except Exception as exc:
        return {
            "status": "error",
            "error": f"Crop model prediction failed: {exc}",
            "recommended_crop": None,
            "crop_probabilities": None,
            "top_crops": [],
            "soil_advisory": None,
        }

    try:
        soil_advisory = get_soil_advisory(
            N, P, K, temperature, humidity, ph, rainfall,
            crop=str(predicted_crop),
        )
    except Exception:
        soil_advisory = None

    return {
        "status": "success",
        "error": None,
        "recommended_crop": str(predicted_crop),
        "crop_probabilities": crop_probabilities,
        "top_crops": top_crops,
        "soil_advisory": soil_advisory,
    }


# -----------------------------
# Image pipeline
# -----------------------------

def analyze_soil_image(
    image_input,
    image_model_path=None,
    confidence_threshold=0.6,
):
    """
    Run the soil image classification pipeline.

    Parameters
    ----------
    image_input : str, pathlib.Path, PIL.Image, or file-like
    image_model_path : str or None  — override model path
    confidence_threshold : float

    Returns
    -------
    dict with keys:
        status          (str)  : "success" or "error"
        error           (str or None)
        predicted_class (str or None)
        confidence      (float or None)
        is_confident    (bool)
        warning         (str or None)
        all_probabilities (dict or None)
        soil_advisory   (dict or None)
    """
    if image_input is None:
        return {
            "status": "error",
            "error": "No image provided.",
            "predicted_class": None,
            "confidence": None,
            "is_confident": False,
            "warning": None,
            "all_probabilities": None,
            "soil_advisory": None,
        }

    try:
        prediction = predict_soil_image(
            image_input,
            model_path=image_model_path,
            confidence_threshold=confidence_threshold,
        )

    except FileNotFoundError as exc:
        return {
            "status": "error",
            "error": f"Image model not found: {exc}",
            "predicted_class": None,
            "confidence": None,
            "is_confident": False,
            "warning": None,
            "all_probabilities": None,
            "soil_advisory": None,
        }

    except (TypeError, ValueError) as exc:
        return {
            "status": "error",
            "error": f"Invalid image input: {exc}",
            "predicted_class": None,
            "confidence": None,
            "is_confident": False,
            "warning": None,
            "all_probabilities": None,
            "soil_advisory": None,
        }

    except Exception as exc:
        return {
            "status": "error",
            "error": f"Image classification failed: {exc}",
            "predicted_class": None,
            "confidence": None,
            "is_confident": False,
            "warning": None,
            "all_probabilities": None,
            "soil_advisory": None,
        }

    try:
        soil_advisory = get_soil_type_advisory(prediction["predicted_class"])
    except Exception:
        soil_advisory = None

    return {
        "status": "success",
        "error": None,
        "predicted_class": prediction["predicted_class"],
        "confidence": prediction["confidence"],
        "is_confident": prediction["is_confident"],
        "warning": prediction["warning"],
        "all_probabilities": prediction["all_probabilities"],
        "soil_advisory": soil_advisory,
    }


# -----------------------------
# Combined guidance
# -----------------------------

def synthesize_combined_guidance(numeric_result, image_result):
    """
    Produce integrated agronomic guidance when both pipeline results are available.

    This function describes physical/agronomic management tips for the
    identified soil type and notes where the numeric pipeline's crop
    recommendation aligns with that soil type.

    SCIENTIFIC BOUNDARY:
        This function NEVER implies that the image result can measure
        or substitute for numeric soil test values (N, P, K, pH, etc.).

    Parameters
    ----------
    numeric_result : dict  — output of analyze_numeric_inputs()
    image_result   : dict  — output of analyze_soil_image()

    Returns
    -------
    dict with keys:
        soil_type_from_image     (str or None)
        crop_from_numeric        (str or None)
        soil_crop_compatibility  (bool or None)
        affinity_crops           (list)
        guidance_notes           (list of str)
        boundary_note            (str)
    """
    soil_type = None
    if image_result and image_result.get("status") == "success":
        soil_type = image_result.get("predicted_class")

    crop = None
    if numeric_result and numeric_result.get("status") == "success":
        crop = numeric_result.get("recommended_crop")

    affinity_crops = SOIL_CROP_AFFINITY.get(soil_type, []) if soil_type else []

    compatibility = None
    if soil_type and crop:
        # The crop model emits lowercase labels ("rice") while SOIL_CROP_AFFINITY
        # stores Title Case names ("Rice"), so compare case-insensitively.
        compatibility = crop.lower() in [c.lower() for c in affinity_crops]

    guidance_notes = []

    if soil_type:
        adv = image_result.get("soil_advisory") or {}
        tips = adv.get("management_tips", [])
        for tip in tips:
            guidance_notes.append(f"[{soil_type} soil] {tip}")

    if soil_type and crop:
        if compatibility:
            guidance_notes.append(
                f"The numerically recommended crop ({crop}) is well-suited to "
                f"{soil_type} soil."
            )
        else:
            guidance_notes.append(
                f"Note: {crop} is not listed among common crops for {soil_type} "
                "soil. Verify with a local agronomist before planting."
            )

    if not guidance_notes:
        guidance_notes.append(
            "Provide both numeric inputs and a soil image for integrated guidance."
        )

    return {
        "soil_type_from_image": soil_type,
        "crop_from_numeric": crop,
        "soil_crop_compatibility": compatibility,
        "affinity_crops": affinity_crops,
        "guidance_notes": guidance_notes,
        "boundary_note": BOUNDARY_NOTE,
    }


# -----------------------------
# Reverse lookup pipeline (Crop -> Soil & Requirements)
# -----------------------------

def _normalize_crop_key(name):
    """Normalize a crop name for forgiving, case- and space-insensitive matching."""
    return name.strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def load_crop_dataset_stats(data_path=None):
    """
    Load (and cache) per-crop min/mean/max feature summaries from Crop_recommendation.csv.

    The dataset file is read-only and never modified.

    Parameters
    ----------
    data_path : str or pathlib.Path or None
        Override path to Crop_recommendation.csv. Defaults to project root.

    Returns
    -------
    dict : {crop_name: {"sample_count": int, "stats": {feature: {"min", "mean", "max"}}}}

    Raises
    ------
    FileNotFoundError : if the CSV file does not exist
    RuntimeError      : if the CSV file cannot be read or parsed
    """
    global _CACHED_CROP_STATS

    if data_path is None and _CACHED_CROP_STATS is not None:
        return _CACHED_CROP_STATS

    path = pathlib.Path(data_path) if data_path else _CROP_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Crop dataset not found at: {path}\n"
            "Expected Crop_recommendation.csv in the project root."
        )

    try:
        df = pd.read_csv(str(path))
        df.columns = df.columns.str.strip()
        if "label" not in df.columns:
            raise ValueError("Missing 'label' column in crop dataset.")
        missing_cols = [c for c in NUMERIC_INPUT_KEYS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing feature columns in crop dataset: {missing_cols}")

        df["label"] = df["label"].astype(str).str.strip().str.lower()

        computed = {}
        for crop_label, group in df.groupby("label"):
            feature_stats = {}
            for col in NUMERIC_INPUT_KEYS:
                series = pd.to_numeric(group[col], errors="raise")
                feature_stats[col] = {
                    "min": round(float(series.min()), 2),
                    "mean": round(float(series.mean()), 2),
                    "max": round(float(series.max()), 2),
                }
            computed[crop_label] = {
                "sample_count": int(len(group)),
                "stats": feature_stats,
            }
    except Exception as exc:
        raise RuntimeError(f"Failed to load crop dataset stats from '{path}': {exc}") from exc

    if data_path is None:
        _CACHED_CROP_STATS = computed

    return computed


def get_supported_crops():
    """Return sorted list of canonical crop names supported by reverse lookup."""
    return sorted(CROP_PROFILES.keys())


def _crop_lookup_error(message):
    """Build a consistent error payload for lookup_crop_details()."""
    return {
        "status": "error",
        "error": message,
        "crop_name": None,
        "display_name": None,
        "suitable_soil_types": [],
        "soil_details": [],
        "soil_preferences": None,
        "growing_season": None,
        "nutrient_requirements": None,
        "climate_requirements": None,
        "management_tips": [],
        "dataset_sample_count": 0,
        "data_source_note": None,
        "caution": None,
    }


def lookup_crop_details(crop_name, data_path=None):
    """
    Reverse lookup: given a crop name, return suitable soil types, dataset-observed
    nutrient/pH/climate ranges, growing season, and management guidance.

    Parameters
    ----------
    crop_name : str
        Name of a supported crop (case-insensitive; ignores spaces/hyphens).
    data_path : str or pathlib.Path or None
        Optional override path to Crop_recommendation.csv.

    Returns
    -------
    dict with keys:
        status                 (str) : "success" or "error"
        error                  (str or None)
        crop_name              (str or None)
        display_name           (str or None)
        suitable_soil_types    (list of str)
        soil_details           (list of dict)
        soil_preferences       (str or None)
        growing_season         (str or None)
        nutrient_requirements  (dict or None)
        climate_requirements   (dict or None)
        management_tips        (list of str)
        dataset_sample_count   (int)
        data_source_note       (str or None)
        caution                (str or None)
    """
    if not isinstance(crop_name, str) or not crop_name.strip():
        return _crop_lookup_error(
            "Please enter a crop name. Supported crops: "
            + ", ".join(c.title() for c in get_supported_crops())
            + "."
        )

    norm_map = {_normalize_crop_key(k): k for k in CROP_PROFILES}
    canonical = norm_map.get(_normalize_crop_key(crop_name))

    if canonical is None:
        return _crop_lookup_error(
            f"Crop '{crop_name.strip()}' is not in the TerraLogic crop dataset. "
            "Supported crops are: "
            + ", ".join(c.title() for c in get_supported_crops())
            + "."
        )

    try:
        all_stats = load_crop_dataset_stats(data_path=data_path)
    except (FileNotFoundError, RuntimeError) as exc:
        return _crop_lookup_error(str(exc))

    crop_stats_entry = all_stats.get(canonical)
    if crop_stats_entry is None:
        return _crop_lookup_error(
            f"No dataset records found for crop '{canonical}'."
        )

    profile = CROP_PROFILES[canonical]
    raw_stats = crop_stats_entry["stats"]
    sample_count = crop_stats_entry["sample_count"]

    nutrient_requirements = {}
    for key in _NUTRIENT_KEYS:
        entry = dict(raw_stats[key])
        entry["unit"] = _FEATURE_UNITS[key]
        if key == "ph":
            entry["status"] = ph_analysis(entry["mean"])
        nutrient_requirements[key] = entry

    climate_requirements = {}
    for key in _CLIMATE_KEYS:
        entry = dict(raw_stats[key])
        entry["unit"] = _FEATURE_UNITS[key]
        climate_requirements[key] = entry

    soil_details = []
    for soil_type in profile["suitable_soil_types"]:
        if soil_type in SOIL_CLASSES:
            adv = get_soil_type_advisory(soil_type)
            soil_details.append({
                "soil_type": soil_type,
                "description": adv["description"],
                "characteristics": adv["characteristics"],
            })

    return {
        "status": "success",
        "error": None,
        "crop_name": canonical,
        "display_name": canonical.title(),
        "suitable_soil_types": list(profile["suitable_soil_types"]),
        "soil_details": soil_details,
        "soil_preferences": profile["soil_preferences"],
        "growing_season": profile["growing_season"],
        "nutrient_requirements": nutrient_requirements,
        "climate_requirements": climate_requirements,
        "management_tips": list(profile["management_tips"]),
        "dataset_sample_count": sample_count,
        "data_source_note": (
            f"Numeric ranges (N, P, K, pH, temperature, humidity, rainfall) are "
            f"computed from {sample_count} samples of '{canonical}' in "
            "Crop_recommendation.csv. Soil-type suitability reflects general "
            "agronomic guidance."
        ),
        "caution": (
            "Dataset ranges reflect historical training samples and general "
            "agronomic guidance, not a guarantee for every farm. Always verify "
            "field nutrient levels with a laboratory soil test."
        ),
    }


# -----------------------------
# Master entrypoint
# -----------------------------

def run_terralogic_advisory(
    numeric_inputs=None,
    image_input=None,
    crop_model_path=None,
    image_model_path=None,
    confidence_threshold=0.6,
    crop_name=None,
    crop_data_path=None,
):
    """
    Master entrypoint for TerraLogic Advisor.

    Orchestrates workflows depending on what is provided:
      - numeric-only   : numeric_inputs dict, no image_input
      - image-only     : image_input, no numeric_inputs
      - combined       : both numeric_inputs and image_input
      - crop_lookup    : reverse lookup via crop_name

    Parameters
    ----------
    numeric_inputs : dict or None
        Keys: N, P, K, temperature, humidity, ph, rainfall (all float/int).
    image_input : str, pathlib.Path, PIL.Image, file-like, or None
        Soil photograph.
    crop_model_path : str or None
        Override path to crop_model.pkl.
    image_model_path : str or None
        Override path to soil_mobilenetv2.keras.
    confidence_threshold : float
        Minimum confidence for image prediction (default 0.60).
    crop_name : str or None
        Optional crop name for reverse crop -> soil & requirements lookup.
    crop_data_path : str or None
        Optional override path to Crop_recommendation.csv.

    Returns
    -------
    dict with keys:
        workflow            (str)  : "numeric_only" | "image_only" | "combined" | "crop_lookup" | "error"
        numeric_result      (dict or None)
        image_result        (dict or None)
        combined_guidance   (dict or None) : only present in "combined" workflow
        error               (str or None)  : top-level error if no input provided
        crop_lookup_result  (dict, optional) : present when crop_name is supplied

    Raises
    ------
    Nothing — all errors are captured and returned in the result dict.
    """
    has_numeric = numeric_inputs is not None
    has_image = image_input is not None
    has_crop = crop_name is not None

    if not has_numeric and not has_image and not has_crop:
        return {
            "workflow": "error",
            "numeric_result": None,
            "image_result": None,
            "combined_guidance": None,
            "error": (
                "No inputs provided. Supply numeric_inputs (dict), "
                "image_input (file path, PIL Image, or file-like object), "
                "and/or crop_name (str)."
            ),
        }

    numeric_result = None
    image_result = None
    combined_guidance = None
    crop_lookup_result = None

    if has_numeric:
        try:
            numeric_result = analyze_numeric_inputs(
                numeric_inputs["N"],
                numeric_inputs["P"],
                numeric_inputs["K"],
                numeric_inputs["temperature"],
                numeric_inputs["humidity"],
                numeric_inputs["ph"],
                numeric_inputs["rainfall"],
                crop_model_path=crop_model_path,
            )
        except KeyError as exc:
            numeric_result = {
                "status": "error",
                "error": f"Missing numeric input key: {exc}",
                "recommended_crop": None,
                "crop_probabilities": None,
                "top_crops": [],
                "soil_advisory": None,
            }

    if has_image:
        image_result = analyze_soil_image(
            image_input,
            image_model_path=image_model_path,
            confidence_threshold=confidence_threshold,
        )

    if has_crop:
        crop_lookup_result = lookup_crop_details(
            crop_name,
            data_path=crop_data_path,
        )

    if has_numeric and has_image:
        workflow = "combined"
        combined_guidance = synthesize_combined_guidance(numeric_result, image_result)
    elif has_numeric:
        workflow = "numeric_only"
    elif has_image:
        workflow = "image_only"
    else:
        workflow = "crop_lookup"

    response = {
        "workflow": workflow,
        "numeric_result": numeric_result,
        "image_result": image_result,
        "combined_guidance": combined_guidance,
        "error": None,
    }
    if has_crop:
        response["crop_lookup_result"] = crop_lookup_result

    return response
