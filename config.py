"""Central configuration."""
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "change-this-in-production")
    DATABASE = os.path.join(BASE_DIR, "instance", "rentinspect.db")
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    REPORT_FOLDER = os.path.join(BASE_DIR, "generated_reports")
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB per request
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    # Optional custom-trained YOLO weights (see README). If this file does not
    # exist, only the classical OpenCV analysis runs.
    YOLO_WEIGHTS = os.environ.get(
        "YOLO_WEIGHTS", os.path.join(BASE_DIR, "models_weights", "damage.pt")
    )
    YOLO_CONFIDENCE = 0.25
    # Set USE_TRANSFORMERS=1 to use a Hugging Face summarizer if installed.
    USE_TRANSFORMERS = os.environ.get("USE_TRANSFORMERS", "0") == "1"
    ROOM_TYPES = ["Living Room", "Bedroom", "Kitchen", "Bathroom", "Balcony", "Hallway", "Other"]
