import json, os
import pandas as pd

BASE = "/media/pradeep/HDD/COLLEGE/sem 6/NLP project/Dataset"
HUM_DIR = os.path.join(BASE, "humanitarian")
INF_DIR = os.path.join(BASE, "informativeness")
OUT_DIR = os.path.join(BASE, "processed")
os.makedirs(OUT_DIR, exist_ok=True)

DANGER_MAP = {
    "injured_or_dead_people": "High",
    "missing_and_found_people": "High",
    "requests_or_needs": "High",
    "displaced_and_evacuations": "High",
    "affected_individual": "High",
    "infrastructure_and_utilities_damage": "Medium",
    "caution_and_advice": "Medium",
    "disease_related": "Medium",
    "physical_landslide": "Medium",
    "terrorism_related": "High",
    "donation_and_volunteering": "Low",
    "response_efforts": "Low",
    "other_relevant_information": "Low",
    "sympathy_and_support": "Low",
    "personal_update": "Low",
    "not_humanitarian": "None"
}

def load_split(folder, name):
    with open(os.path.join(folder, f"{name}.json"), "r", encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))

hum_train = load_split(HUM_DIR, "train")
hum_test = load_split(HUM_DIR, "test")
inf_train = load_split(INF_DIR, "train")
inf_test = load_split(INF_DIR, "test")

hum_train = hum_train[hum_train["lang"] == "en"].copy()
hum_test = hum_test[hum_test["lang"] == "en"].copy()

hum_train["danger_level"] = hum_train["class_label"].map(DANGER_MAP).fillna("Low")
hum_test["danger_level"] = hum_test["class_label"].map(DANGER_MAP).fillna("Low")

hum_train["is_emergency"] = (hum_train["danger_level"] != "None").astype(int)
hum_test["is_emergency"] = (hum_test["danger_level"] != "None").astype(int)

hum_train[["id", "event", "text", "is_emergency", "danger_level"]].to_csv(
    os.path.join(OUT_DIR, "en_train.csv"), index=False
)

test_sample = pd.concat(
    [g.sample(min(len(g), 125), random_state=42) for _, g in hum_test.groupby("danger_level")],
    ignore_index=True
)
test_sample[["id", "event", "text", "is_emergency", "danger_level"]].to_csv(
    os.path.join(OUT_DIR, "en_test_500.csv"), index=False
)

print("Humanitarian EN Train:\n", hum_train["danger_level"].value_counts())
print("\nBalanced EN Test Sample (for translation):\n", test_sample["danger_level"].value_counts())
print("\nInformativeness Train:\n", inf_train["class_label"].value_counts())