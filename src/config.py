from pathlib import Path

# Project directory structure
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_ZIP_PATH = DATA_DIR / "plantvillage-dataset.zip"
EXTRACTED_DIR = DATA_DIR / "plantvillage dataset" / "color"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"

# Artifact paths
MODEL_FILENAME = "tomatoes_disease_prediction_model.pt"
MODEL_PATH = MODELS_DIR / MODEL_FILENAME
CLASS_INDICES_PATH = MODELS_DIR / "class_indices.json"


# Remote fallback for Streamlit Cloud deployment (Google Drive model file ID)
GDRIVE_FILE_ID = "1cqWyxtZ0bkzrx1t19g6qeUaj0vdsh66I"
GDRIVE_URL = f"https://google.com{GDRIVE_FILE_ID}"


# Training & preprocessing hyperparameters
SEED = 0
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
VALIDATION_SPLIT = 0.2
EPOCHS = 10
CONFIDENCE_THRESHOLD = 0.60

# Human-readable labels & agronomic guidance for the 10 PlantVillage Tomato classes
DISEASE_INFO = {
    "Tomato___Bacterial_spot": {
        "display_name": "Bacterial Spot",
        "severity": "Moderate to High",
        "advice": [
            "Remove and destroy heavily infected leaves; avoid working in wet foliage.",
            "Switch from overhead sprinklers to drip irrigation to reduce leaf wetness.",
            "Apply copper-based bactericides preventatively during warm, humid weather.",
        ],
    },
    "Tomato___Early_blight": {
        "display_name": "Early Blight",
        "severity": "Moderate",
        "advice": [
            "Prune lower leaves showing concentric target-like rings and mulch around stems.",
            "Rotate crops away from nightshades (tomatoes, potatoes) for at least 2 years.",
            "Use recommended fungicides (e.g., chlorothalonil or mancozeb) if spread persists.",
        ],
    },
    "Tomato___Late_blight": {
        "display_name": "Late Blight",
        "severity": "High (Rapid Spread)",
        "advice": [
            "Act immediately: remove and bag infected plants to protect neighboring crops.",
            "Improve airflow through staking and pruning; avoid evening watering.",
            "Consult local agricultural extension services for targeted blight fungicides.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "display_name": "Leaf Mold",
        "severity": "Low to Moderate",
        "advice": [
            "Increase greenhouse or canopy ventilation and lower relative humidity below 85%.",
            "Water at the base of the plant early in the day so foliage dries quickly.",
            "Remove older lower leaves to improve air circulation.",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "display_name": "Septoria Leaf Spot",
        "severity": "Moderate",
        "advice": [
            "Strip off spotted lower leaves and sanitize pruning shears between plants.",
            "Apply organic mulch to prevent soil-borne spores from splashing onto leaves.",
            "Control weeds in the nightshade family that harbor the fungus.",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "display_name": "Two-Spotted Spider Mite",
        "severity": "Moderate",
        "advice": [
            "Inspect the undersides of stippled or yellowing leaves for fine webbing.",
            "Spray foliage undersides firmly with water or insecticidal soap / neem oil.",
            "Avoid broad-spectrum insecticides that kill natural predatory mites.",
        ],
    },
    "Tomato___Target_Spot": {
        "display_name": "Target Spot",
        "severity": "Moderate",
        "advice": [
            "Remove affected lower foliage and clear crop debris after harvest.",
            "Ensure proper plant spacing and staking to keep the lower canopy dry.",
            "Apply preventative fungicides if humid conditions persist.",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "display_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "severity": "High (Viral)",
        "advice": [
            "No chemical cure exists for viral infections—rogue and destroy infected plants early.",
            "Control whitefly vectors using yellow sticky traps, reflective mulches, or netting.",
            "Plant TYLCV-resistant tomato varieties in future seasons.",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "display_name": "Tomato Mosaic Virus (ToMV)",
        "severity": "High (Viral)",
        "advice": [
            "Remove infected plants immediately; do not compost diseased plant material.",
            "Wash hands and disinfect tools with a 10% bleach or milk solution after handling.",
            "Use certified disease-free seeds and resistant cultivars.",
        ],
    },
    "Tomato___healthy": {
        "display_name": "Healthy Leaf",
        "severity": "None",
        "advice": [
            "No visible disease symptoms detected—continue regular scouting.",
            "Maintain consistent base watering, balanced fertilization, and good airflow.",
        ],
    },
        "Non_Tomato_Leaf": {
        "display_name": "Non-Tomato Leaf (Out of Scope)",
        "severity": "N/A",
        "advice": [
            "This image does not appear to be a tomato leaf.",
            "Please upload a clear, single-leaf photo from a tomato plant.",
        ],
    },

}
