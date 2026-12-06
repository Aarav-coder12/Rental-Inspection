"""Lightweight text analysis: categorisation, keywords, summaries.

Works fully offline with no model downloads. If USE_TRANSFORMERS=1 and the
`transformers` package is installed, summarize() uses a Hugging Face
summarization model instead of the extractive method.
"""
import re
from collections import Counter

STOPWORDS = set("""a an the and or of in on at to for with by from is are was were be been this that these
those it its as into than then there their they them which who whom whose while also not no may might
can could should would will shall has have had do does did image region visible possible detected""".split())

CATEGORY_RULES = {
    "Structural": ["crack", "cracks", "fracture", "hole", "broken", "damaged door", "damaged window"],
    "Moisture / Stain": ["stain", "stains", "damp", "moisture", "mould", "mold", "leak", "patch"],
    "Surface": ["scratch", "scratches", "scuff", "peeling", "paint", "chip"],
    "Furniture / Fixtures": ["furniture", "chair", "table", "cabinet", "sofa", "bed", "door", "window"],
}


def categorize(text):
    """Return the category with the most keyword hits ('General' if none)."""
    t = text.lower()
    scores = {c: sum(len(re.findall(r"\b" + re.escape(w) + r"\b", t)) for w in ws)
              for c, ws in CATEGORY_RULES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "General"


def categorize_all(text):
    t = text.lower()
    return [c for c, ws in CATEGORY_RULES.items()
            if any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in ws)] or ["General"]


def keywords(text, top=8):
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    counts = Counter(w for w in words if w not in STOPWORDS)
    return [w for w, _ in counts.most_common(top)]


_hf = None


def summarize(text, max_sentences=3, use_transformers=False):
    text = text.strip()
    if not text:
        return ""
    if use_transformers:
        global _hf
        try:
            if _hf is None:
                from transformers import pipeline
                _hf = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
            return _hf(text, max_length=90, min_length=15, truncation=True)[0]["summary_text"]
        except Exception:
            pass  # fall back to extractive summary
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= max_sentences:
        return text
    freq = Counter(w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOPWORDS)
    scored = [(sum(freq[w] for w in re.findall(r"[a-z]{3,}", s.lower())) / (len(s.split()) + 1), i, s)
              for i, s in enumerate(sentences)]
    top = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return " ".join(s for _, _, s in top)
