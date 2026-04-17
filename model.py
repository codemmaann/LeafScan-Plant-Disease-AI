import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "model_weights.joblib"

FEATURE_KEYS = [
    "hsv_h_mean", "hsv_s_mean", "hsv_v_mean",
    "hsv_h_std",  "hsv_s_std",  "hsv_v_std",
    "lab_l_mean", "lab_a_mean", "lab_b_mean",
    "lab_l_std",  "lab_a_std",  "lab_b_std",
    "glcm_contrast", "glcm_correlation", "glcm_energy", "glcm_homogeneity",
    "infected_area_pct", "spot_density", "spot_count", "avg_circularity",
]

# Disease metadata

DISEASE_INFO = {
    "Healthy": {
        "description": (
            "The leaf appears healthy with no significant signs of disease. "
            "Green coloration is uniform and the leaf surface is intact."
        ),
        "recommendations": [
            "Continue regular watering and fertilization schedule",
            "Monitor for early symptoms weekly",
            "Ensure proper sunlight and airflow around plants",
        ],
    },
    "Bacterial_Blight": {
        "description": (
            "Bacterial blight causes water-soaked lesions that turn brown and necrotic. "
            "Angular spots bounded by leaf veins are characteristic."
        ),
        "recommendations": [
            "Remove and destroy infected plant material immediately",
            "Apply copper-based bactericide spray",
            "Avoid overhead irrigation — water at soil level",
            "Improve drainage and spacing between plants",
        ],
    },
    "Leaf_Rust": {
        "description": (
            "Rust diseases produce orange-red pustules on the underside of leaves. "
            "Yellow halos may appear on the upper surface. Spreads rapidly in humid conditions."
        ),
        "recommendations": [
            "Apply systemic fungicide (triazole or strobilurin class)",
            "Remove heavily infected leaves promptly",
            "Plant resistant varieties in future seasons",
            "Reduce leaf wetness by improving plant spacing",
        ],
    },
    "Late_Blight": {
        "description": (
            "Late blight (Phytophthora infestans) causes dark brown water-soaked lesions "
            "with a gray-white moldy border. Highly destructive under cool, wet conditions."
        ),
        "recommendations": [
            "Apply preventative fungicide (chlorothalonil or mancozeb)",
            "Destroy infected tissue — do not compost",
            "Avoid overhead irrigation; water early in the day",
            "Scout fields frequently and act within 24–48 hours of detection",
        ],
    },
    "Powdery_Mildew": {
        "description": (
            "Powdery mildew forms white to grayish powdery spots on leaf surfaces. "
            "Caused by obligate fungal parasites; thrives in warm, dry days with cool nights."
        ),
        "recommendations": [
            "Apply sulfur-based or potassium bicarbonate fungicide",
            "Improve air circulation — prune dense foliage",
            "Avoid excess nitrogen fertilization",
            "Use resistant cultivars in next planting",
        ],
    },
    "Leaf_Spot": {
        "description": (
            "Leaf spot diseases produce circular to oval lesions with defined margins, "
            "often with a darker border and lighter center. Caused by various fungi and bacteria."
        ),
        "recommendations": [
            "Apply broad-spectrum fungicide as a preventive measure",
            "Remove infected debris from the soil surface",
            "Avoid wetting foliage during irrigation",
            "Rotate crops annually to break the disease cycle",
        ],
    },
}

def _display_name(cls: str) -> str:
    return cls.replace("_", " ")


# Model Loading

_cache = {}

def _load_model():
    if "pipeline" in _cache:
        return _cache["pipeline"], _cache["class_names"]
    if MODEL_PATH.exists():
        payload = joblib.load(MODEL_PATH)
        _cache["pipeline"]    = payload["pipeline"]
        _cache["class_names"] = payload["class_names"]
        return _cache["pipeline"], _cache["class_names"]
    return None, None


# Sklearn Prediction

def _predict_sklearn(features: dict) -> dict:
    pipeline, class_names = _load_model()
    vec = np.array([features.get(k, 0.0) for k in FEATURE_KEYS], dtype=np.float32).reshape(1, -1)

    proba      = pipeline.predict_proba(vec)[0]
    pred_idx   = int(np.argmax(proba))
    predicted  = class_names[pred_idx]
    confidence = float(proba[pred_idx]) * 100.0
    all_scores = {_display_name(c): float(p) for c, p in zip(class_names, proba)}

    info          = DISEASE_INFO.get(predicted, list(DISEASE_INFO.values())[0])
    infected_pct  = features.get("infected_area_pct", 0.0)
    certainty_pen = (1.0 - confidence / 100.0) * 20.0
    severity = min(infected_pct * 0.5, 18.0) if predicted == "Healthy" else min(infected_pct * 0.9 + certainty_pen, 99.0)

    return {
        "disease_name":    _display_name(predicted),
        "confidence":      confidence,
        "severity_score":  severity,
        "description":     info["description"],
        "recommendations": info["recommendations"],
        "all_scores":      all_scores,
        "model_type":      "Scikit-learn (Voting Ensemble)",
    }


# Rule-based Fallback

_RULE_PROFILES = {
    "Healthy":          {"infected_area_pct":(0,10),   "hsv_s_mean":(0.25,1.0),"glcm_homogeneity":(0.5,1.0),"spot_count":(0,5)},
    "Bacterial Blight": {"infected_area_pct":(15,60),  "hsv_h_mean":(0.0,0.15),"glcm_contrast":(0.3,1.0),   "avg_circularity":(0.2,0.5)},
    "Leaf Rust":        {"infected_area_pct":(10,55),  "hsv_h_mean":(0.04,0.12),"hsv_s_mean":(0.3,1.0),      "spot_count":(5,200)},
    "Late Blight":      {"infected_area_pct":(25,90),  "hsv_v_mean":(0.0,0.45),"glcm_contrast":(0.4,1.0),   "spot_density":(0.2,1.0)},
    "Powdery Mildew":   {"infected_area_pct":(5,50),   "hsv_s_mean":(0.0,0.25),"glcm_energy":(0.3,1.0),     "lab_l_mean":(0.6,1.0)},
    "Leaf Spot":        {"infected_area_pct":(8,50),   "avg_circularity":(0.5,1.0),"spot_count":(3,100),     "glcm_contrast":(0.2,0.8)},
}

def _score_rule(features, signature):
    score, count = 0.0, 0
    for feat, (lo, hi) in signature.items():
        val = features.get(feat, 0.0)
        if lo <= val <= hi:
            center = (lo + hi) / 2.0
            half   = (hi - lo) / 2.0 + 1e-9
            score += 1.0 - abs(val - center) / half * 0.4
        else:
            dist = min(abs(val - lo), abs(val - hi))
            score += max(0.0, 0.3 - dist * 0.5)
        count += 1
    return score / count if count else 0.0

def _predict_fallback(features: dict) -> dict:
    raw   = {d: _score_rule(features, sig) for d, sig in _RULE_PROFILES.items()}
    vals  = np.array(list(raw.values()), dtype=np.float64)
    vals -= vals.max()
    probs = np.exp(vals * 3.0); probs /= probs.sum()
    all_scores = dict(zip(raw.keys(), probs.tolist()))
    predicted  = max(all_scores, key=all_scores.get)
    confidence = all_scores[predicted] * 100.0

    key  = predicted.replace(" ", "_")
    info = DISEASE_INFO.get(key, list(DISEASE_INFO.values())[0])
    infected_pct  = features.get("infected_area_pct", 0.0)
    certainty_pen = (1.0 - confidence / 100.0) * 20.0
    severity = min(infected_pct * 0.5, 18.0) if predicted == "Healthy" else min(infected_pct * 0.9 + certainty_pen, 99.0)

    return {
        "disease_name":    predicted,
        "confidence":      confidence,
        "severity_score":  severity,
        "description":     info["description"],
        "recommendations": info["recommendations"],
        "all_scores":      all_scores,
    }


# Public API

def predict_disease(features: dict) -> dict:
    pipeline, _ = _load_model()
    if pipeline is not None:
        return _predict_sklearn(features)
    return _predict_fallback(features)

def is_model_trained() -> bool:
    return MODEL_PATH.exists()
