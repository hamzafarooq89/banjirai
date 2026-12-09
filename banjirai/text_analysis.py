"""Reads the report message (Malay or English): urgency and water depth hints.

Rule-based so it runs offline with no training data. Replace with a fine-tuned
XLM-R model once labelled Malaysian flood messages are collected.
"""
import re

URGENT = {
    # Malay
    "terperangkap": 3, "tolong": 2, "selamatkan": 3, "bantuan": 1, "bot": 2, "perahu": 2,
    "warga emas": 2, "orang tua": 2, "bayi": 2, "budak": 1, "sakit": 2, "oku": 2,
    "naik bumbung": 3, "atas bumbung": 3, "lemas": 3, "hanyut": 3, "kecemasan": 2,
    # English
    "trapped": 3, "help": 2, "rescue": 3, "boat": 2, "elderly": 2, "baby": 2,
    "sick": 2, "disabled": 2, "roof": 3, "drowning": 3, "swept": 3, "emergency": 2,
}

# Ordered from deepest to shallowest so the strongest phrase wins.
DEPTH_HINTS = [
    ("above_waist", ["paras dada", "paras leher", "chest", "neck", "bumbung", "roof", "tenggelam", "submerged"]),
    ("waist", ["paras pinggang", "pinggang", "waist", "paras peha", "thigh"]),
    ("knee", ["paras lutut", "lutut", "knee"]),
    ("ankle", ["buku lali", "ankle", "sikit", "sedikit", "ankle-deep"]),
]

FLOOD_WORDS = ["banjir", "flood", "air naik", "limpah", "water rising", "inundat", "banjir kilat", "flash flood"]


def analyse(text: str):
    t = (text or "").lower()
    score = sum(w for k, w in URGENT.items() if re.search(r"\b" + re.escape(k) + r"\b", t))
    depth = next((cls for cls, keys in DEPTH_HINTS if any(k in t for k in keys)), None)
    cm = re.search(r"(\d{1,3})\s*(cm|sm)\b", t)
    if cm and depth is None:
        v = int(cm.group(1))
        depth = "ankle" if v < 25 else "knee" if v < 60 else "waist" if v < 110 else "above_waist"
    return {
        "mentions_flood": any(k in t for k in FLOOD_WORDS),
        "urgency_score": score,
        "urgency": "high" if score >= 3 else "medium" if score >= 1 else "low",
        "text_depth": depth,
    }
