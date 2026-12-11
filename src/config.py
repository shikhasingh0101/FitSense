
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
REPORT_DIR = ARTIFACT_DIR / "reports"
FIGURE_DIR = ARTIFACT_DIR / "figures"

DATA_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"

SEED = 42

ACTIVITY_NAMES = {
    "WALKING": "Walking",
    "WALKING_UPSTAIRS": "Walking upstairs",
    "WALKING_DOWNSTAIRS": "Walking downstairs",
    "SITTING": "Sitting",
    "STANDING": "Standing",
    "LAYING": "Lying down",
}
