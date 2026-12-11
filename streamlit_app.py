from __future__ import annotations

from datetime import date
from pathlib import Path
import base64
import html
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
ASSETS_DIR = BASE_DIR / "assets"
HERO_IMAGE = ASSETS_DIR / "spiderdrive-bmw-hero.webp"
SPIDER_IMAGE = ASSETS_DIR / "scroll-spider.png"

YEAR_NOW = date.today().year
INR_TO_USD = 92.93

FUEL_TYPES = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
SELLER_TYPES = ["Individual", "Dealer", "Trustmark Dealer"]
TRANSMISSIONS = ["Manual", "Automatic"]
OWNERS = [
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner",
    "Test Drive Car",
]

st.set_page_config(
    page_title="SPIDERDRIVE AI — Know Your Car's Worth",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_model():
    """Load and cache the trained scikit-learn pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def read_metrics():
    """Load real model evaluation metrics from model/metrics.json."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data
def image_data_uri(path_str: str) -> str:
    """Encode a local image asset as a base64 data URI for CSS/HTML embedding."""
    path = Path(path_str)
    if not path.exists():
        return ""
    ext = path.suffix.lower()
    mime = "image/webp" if ext == ".webp" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def get_brands(pipeline) -> list[str]:
    """Extract the exact brand categories learned by the OneHotEncoder."""
    try:
        prep = pipeline.named_steps["preprocessor"]
        cat_pipe = prep.named_transformers_["cat"]
        encoder = cat_pipe.named_steps["encoder"]
        columns = list(prep.transformers_[1][2])
        idx = columns.index("brand_grouped")
        return sorted(str(x) for x in encoder.categories_[idx])
    except (KeyError, ValueError, AttributeError, IndexError, TypeError):
        return []


def build_brand_options(known_brands: list[str]) -> list[str]:
    """Order known brands alphabetically with 'Other' placed at the end."""
    brands = [b for b in known_brands if b != "Other"]
    if "Other" in known_brands or not brands:
        brands.append("Other")
    return brands

