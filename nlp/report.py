"""Neutral, factual report text generated from detection results.

Templates (not a language model) are used on purpose: the wording is
deterministic, reviewable, and never attributes cause or blame.
"""
from cv.detector import CATEGORY_LABELS


def region_phrase(x, y, w, h, img_w, img_h):
    cx, cy = (x + w / 2) / img_w, (y + h / 2) / img_h
    v = "upper" if cy < 0.33 else "lower" if cy > 0.66 else "middle"
    hz = "left" if cx < 0.33 else "right" if cx > 0.66 else "centre"
    return "central area" if (v, hz) == ("middle", "centre") else f"{v} {hz} area"


def describe_detection(category, confidence, source, room, location):
    label = CATEGORY_LABELS.get(category, category.replace("other:", "").replace("_", " ").title())
    how = "a heuristic image-processing check" if source == "opencv-heuristic" else "a trained detection model"
    return (f"{label} flagged by {how} in the {location} of the {room} image "
            f"(automated score {confidence:.2f}). This is an unverified automated observation "
            f"and does not establish severity, cause, or responsibility.")


def label_of(category):
    return CATEGORY_LABELS.get(category, category.replace("other:", "").replace("_", " ").title())


def inspection_summary(room, observations, notes=""):
    """observations: sqlite rows/dicts with category, status."""
    active = [o for o in observations if o["status"] != "rejected"]
    confirmed = [o for o in active if o["status"] == "confirmed"]
    pending = [o for o in active if o["status"] == "pending"]
    rejected = len(observations) - len(active)
    if not observations:
        text = (f"No automated observations were recorded for the {room}. This does not guarantee "
                f"the absence of defects; the automated checks only cover limited visible patterns.")
    else:
        kinds = sorted({label_of(o["category"]).lower() for o in active})
        text = (f"{len(observations)} automated observation(s) were generated for the {room}: "
                f"{len(confirmed)} confirmed by a reviewer, {len(pending)} awaiting review, "
                f"{rejected} rejected as incorrect.")
        if kinds:
            text += " Categories noted: " + ", ".join(kinds) + "."
    if notes.strip():
        text += f" Reviewer notes: {notes.strip()}"
    return text


def comparison_summary(room, before_date, after_date, before_obs, after_obs, change_percent, aligned):
    b = {label_of(o["category"]) for o in before_obs if o["status"] != "rejected"}
    a = {label_of(o["category"]) for o in after_obs if o["status"] != "rejected"}
    parts = [f"Comparison of the {room} between inspections dated {before_date[:10]} and {after_date[:10]}."]
    parts.append(f"Approximately {change_percent:.1f}% of the compared image area differs visually"
                 + ("." if aligned else " (images could not be automatically aligned, so this figure is less reliable)."))
    parts.append(f"Previously recorded issue types: {', '.join(sorted(b)) or 'none'}.")
    new = a - b
    parts.append(f"Issue types in the later inspection not recorded earlier: {', '.join(sorted(new)) or 'none'}.")
    parts.append("Visual differences may result from lighting, camera angle, or moved objects. "
                 "This comparison cannot establish when any change occurred or who is responsible.")
    return " ".join(parts)
