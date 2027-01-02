"""Possible reasons for a low top score.

These are checks on the scores, the photo and the details entered. They are NOT a readout of the model's
internal reasoning, and the thresholds are simple heuristics that have not been validated.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from PIL import Image, ImageFilter

from . import config

CLOSE_GAP = 0.10                                  # top-1 minus top-2 below this = near tie
DARK, BRIGHT, FLAT, BLURRY = 60, 200, 25, 60      # on 0-255 grayscale

# (classes that must include both predictions, why they can look alike)
LOOKALIKES = [
    # Inflammatory and infectious conditions
    ({"eczema", "tinea"},
     "Both can cause itchy, red and scaly patches of skin."),

    ({"eczema", "scabies"},
     "Both can cause intense itching, redness and small skin bumps."),

    ({"tinea", "scabies"},
     "Both can cause itchy, reddish and sometimes scaly skin."),

    ({"eczema", "acne"},
     "Both can sometimes appear as inflamed, reddish skin bumps."),

    ({"acne", "scabies"},
     "Both can produce small, red, pimple-like bumps."),

    ({"acne", "tinea"},
     "Both can appear as small, red and inflamed skin bumps."),

    ({"acne", "df"},
     "Both can appear as small, firm and raised skin bumps."),

    ({"tinea", "akiec"},
     "Both can appear as rough, reddish and scaly patches."),

    ({"eczema", "akiec"},
     "Both can present as persistent, red and scaly skin patches."),

    ({"scc", "eczema"},
     "Both can appear as persistent, reddish and scaly patches."),

    ({"bcc", "eczema"},
     "Superficial basal cell carcinoma can resemble a red eczema patch."),

    ({"scc", "tinea"},
     "Both can appear as reddish and scaly skin patches."),

    # Pigmented skin conditions
    ({"nv", "mel"},
     "Both can appear as brown or black pigmented spots."),

    ({"bkl", "mel"},
     "A benign keratosis can be dark and irregular, like melanoma."),

    ({"bkl", "nv"},
     "Both can appear as brown, raised and well-defined spots."),

    ({"df", "nv"},
     "Both can appear as small, firm and brownish skin bumps."),

    ({"df", "mel"},
     "A pigmented dermatofibroma can resemble a dark melanoma."),

    ({"df", "bkl"},
     "Both can appear as raised, brownish skin growths."),

    ({"df", "bcc"},
     "Both can appear as firm, raised and sometimes pinkish bumps."),

    ({"nv", "bcc"},
     "A pigmented basal cell carcinoma can resemble a dark mole."),

    ({"bcc", "mel"},
     "Pigmented basal cell carcinoma can resemble a dark melanoma."),

    ({"akiec", "mel"},
     "Pigmented actinic keratosis can resemble melanoma in situ."),

    ({"akiec", "bkl"},
     "Both can appear as rough, scaly and sometimes pigmented patches."),

    ({"nv", "bkl"},
     "Both can appear as brown, raised or flat pigmented spots."),

    ({"mel", "vasc"},
     "Both can sometimes appear as dark, reddish or irregular spots."),

    ({"bkl", "bcc"},
     "Both can appear as brownish, raised or pigmented skin growths."),

    ({"bkl", "vasc"},
     "Both can sometimes appear as dark, raised skin growths."),

    ({"nv", "vasc"},
     "Both can appear as small, dark or reddish skin spots."),

    # Rough and scaly skin growths
    ({"akiec", "scc"},
     "Both can appear as rough, scaly, crusted and reddish patches."),

    ({"akiec", "bcc"},
     "Both can present as persistent, reddish and scaly skin lesions."),

    ({"scc", "bcc"},
     "Both can appear as non-healing, crusted or ulcerated skin growths."),

    ({"scc", "bkl"},
     "Both can appear as thickened, rough and scaly skin growths."),

    ({"scc", "df"},
     "Both can sometimes appear as firm and raised skin growths."),

    ({"bcc", "bkl"},
     "Both can sometimes appear as raised, brownish or irregular growths."),

    # Vascular and reddish skin conditions
    ({"vasc", "bcc"},
     "Both can appear as reddish or purplish raised skin growths."),

    ({"vasc", "df"},
     "Both can appear as small, raised reddish or brownish bumps."),

    ({"vasc", "acne"},
     "Both can appear as small, reddish raised bumps."),

    ({"vasc", "bkl"},
     "Both can sometimes appear as dark, reddish or raised skin spots."),

    ({"vasc", "nv"},
     "Both can appear as small, well-defined reddish or dark spots."),

    ({"vasc", "scc"},
     "Both can sometimes appear as raised, reddish or bleeding skin growths."),

    ({"mel", "scc"},
     "Some melanomas can resemble irregular, crusted skin growths."),

    # Pigment loss and discoloration
    ({"vitiligo", "tinea"},
     "Both can cause lighter patches of skin due to pigment changes."),

    ({"vitiligo", "eczema"},
     "Healed eczema can leave lighter patches resembling vitiligo."),
]

def _image_reasons(img: Image.Image) -> list[str]:
    gray = img.convert("L")
    small = gray.resize((224, 224))
    pixels = np.asarray(small, dtype=np.float32)
    # Edge-response variance as a sharpness measure; the 1 px border is dropped (filter artefacts).
    edges = np.asarray(small.filter(ImageFilter.Kernel(
        (3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)), dtype=np.float32)[1:-1, 1:-1]
    out = []
    if min(img.size) < 224:
        out.append(f"The analysed image is small ({img.width}x{img.height} px), so fine detail is limited.")
    if pixels.mean() < DARK:
        out.append("The photo looks dark. Retake it in even, natural light.")
    elif pixels.mean() > BRIGHT:
        out.append("The photo looks very bright, which can wash out colour and texture.")
    if pixels.std() < FLAT:
        out.append("The photo has low contrast, so the affected area may not stand out from the skin around it.")
    if edges.var() < BLURRY:
        out.append("The photo may be out of focus (blurry) or have little visible texture.")
    return out


def explain(predictions: list[dict], image: Image.Image, sex: str, site: str) -> dict | None:
    """Return None when the top score is at or above the threshold, or no reason applies."""
    top = predictions[0]
    if top["score"] >= config.LOW_SCORE_THRESHOLD:
        return None

    name = lambda p: p["info"]["display_name"]              # noqa: E731
    pct = lambda p: f"{p['score'] * 100:.1f}%"              # noqa: E731
    reasons = []

    if len(predictions) > 1:
        second = predictions[1]
        if top["score"] - second["score"] < CLOSE_GAP:
            reasons.append(f"Near tie: {name(top)} ({pct(top)}) and {name(second)} ({pct(second)}) "
                           "scored close to each other.")

    for a, b in combinations(predictions[:2], 2):   # top 2 only
        for group, why in LOOKALIKES:
            if {a["class_code"], b["class_code"]} <= group:
                reasons.append(f"Look-alikes: {name(a)} and {name(b)} can be hard to tell apart because, {why}")
                break

    if any(p["class_code"] == "unknown" for p in predictions):
        reasons.append("'Unknown' is among the top results, so the photo may not match any condition "
                       "the model was trained on.")

    reasons += _image_reasons(image)

    if sex == "unknown" or site == "unknown":
        reasons.append("Sex or body area was entered as unknown, so the model had less information to use.")

    if not reasons:            # nothing to explain, so no box
        return None

    return {"title": "Why the model is unsure",
            "summary": f"The top score is {pct(top)}, below {config.LOW_SCORE_THRESHOLD * 100:.0f}%.",
            "reasons": reasons,
            "note": "These are likely reasons based on the scores, photo and details entered."}
