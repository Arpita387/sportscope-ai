"""Application-wide constants, schema definitions, and theme tokens for SPORTSCOPE AI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = DATA_DIR / "sportscope.db"
DEMO_DATA_PATH = DATA_DIR / "demo_fitness_data.csv"
INDIA_STATES_GEOJSON_PATH = DATA_DIR / "india_states.geojson"
INDIA_DISTRICTS_GEOJSON_PATH = DATA_DIR / "india_districts.geojson"
LOGO_PATH = ASSETS_DIR / "logo.png"
CSS_PATH = ASSETS_DIR / "style.css"

APP_NAME = "SPORTSCOPE AI"
PROJECT_ID = "SIH26067"
APP_TITLE = "SPORTSCOPE AI – District-Level Sports Talent-Density Intelligence"
APP_TAGLINE = "Discovering India's Sporting Potential Through Data Intelligence."

# Public open-source India District & State GeoJSON references (real boundaries only)
PUBLIC_INDIA_DISTRICTS_GEOJSON_URLS = [
    "https://raw.githubusercontent.com/geohacker/india/master/district/india_district.geojson",
]

PUBLIC_INDIA_STATES_GEOJSON_URLS = [
    "https://raw.githubusercontent.com/geohacker/india/master/state/india_state.geojson",
    "https://gist.githubusercontent.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112/raw/e388c4cae20aa53cb5090210a42ebb9b765c0a36/india_states.geojson",
]

REQUIRED_COLUMNS = [
    "State",
    "District",
]

FITNESS_SCORE_COLUMNS = [
    "Speed_Test_Score",
    "Endurance_Test_Score",
    "Strength_Test_Score",
    "Flexibility_Test_Score",
    "Agility_Test_Score",
    "Balance_Test_Score",
]

DEMOGRAPHIC_COLUMNS = [
    "Total_Participants",
    "Male_Participants",
    "Female_Participants",
    "Average_Age",
    "Average_Height",
    "Average_Weight",
    "BMI_Average",
]

HISTORICAL_COLUMNS = [
    "Historical_Selections",
    "Selection_Rate",
]

ALL_EXPECTED_COLUMNS = (
    REQUIRED_COLUMNS
    + DEMOGRAPHIC_COLUMNS
    + FITNESS_SCORE_COLUMNS
    + HISTORICAL_COLUMNS
)

FEATURE_LABELS = {
    "State": "State / UT",
    "District": "District",
    "Total_Participants": "Total Participants",
    "Male_Participants": "Male Participants",
    "Female_Participants": "Female Participants",
    "Average_Age": "Average Age (yrs)",
    "Average_Height": "Average Height (cm)",
    "Average_Weight": "Average Weight (kg)",
    "BMI_Average": "Average BMI",
    "Speed_Test_Score": "Speed Score",
    "Endurance_Test_Score": "Endurance Score",
    "Strength_Test_Score": "Strength Score",
    "Flexibility_Test_Score": "Flexibility Score",
    "Agility_Test_Score": "Agility Score",
    "Balance_Test_Score": "Balance Score",
    "Historical_Selections": "Historical Selections",
    "Selection_Rate": "Selection Rate (%)",
    "Composite_Fitness_Score": "Composite Fitness Score",
}

CLUSTER_LABEL_COLORS = {
    "High Talent-Density Potential": "#10B981",       # Emerald Green
    "Moderate Talent-Density Potential": "#3B82F6",   # Blue
    "Emerging Talent Potential": "#F59E0B",           # Yellow / Amber
    "Development Priority": "#EF4444",                # Red
}

CLUSTER_LABEL_DESCRIPTIONS = {
    "High Talent-Density Potential": (
        "Districts exhibiting consistently elevated multi-parameter fitness-test indicators "
        "relative to peers. Represents strong fitness-based potential for advanced scouting."
    ),
    "Moderate Talent-Density Potential": (
        "Districts demonstrating balanced, above-baseline fitness performance with selective "
        "strengths suitable for targeted discipline-specific development."
    ),
    "Emerging Talent Potential": (
        "Districts showing promising pockets of athletic fitness performance where structured "
        "training, coaching, and assessment camps may unlock higher potential."
    ),
    "Development Priority": (
        "Districts currently recording lower aggregate fitness indicators that may benefit from "
        "foundational sports infrastructure, nutrition, and grassroots participation programs."
    ),
}

THEME_COLORS = {
    "navy_dark": "#0A1628",
    "navy": "#0F223D",
    "navy_light": "#1E3A5F",
    "emerald": "#10B981",
    "emerald_dark": "#059669",
    "blue_accent": "#3B82F6",
    "slate": "#64748B",
    "bg_light": "#F4F7FB",
    "white": "#FFFFFF",
}
