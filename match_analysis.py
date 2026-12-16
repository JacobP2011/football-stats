from pathlib import Path

import pandas as pd

TARGETS = {
    "Goal difference": "Goals scored minus goals conceded.",
    "Win": "1 for a win; 0 for a draw or loss.",
}
DEFAULT_FEATURES = ["Shots on target", "Opponent shots on target", "Yellow cards", "Red cards", "Fouls"]
MATCH_FILE = Path(__file__).with_name("real_madrid_2025_26.csv")


def load_matches(path=MATCH_FILE):
    matches = pd.read_csv(path)
    matches["Goal difference"] = matches["Goals for"] - matches["Goals against"]
    matches["Win"] = matches["Goal difference"].gt(0).where(matches["Goal difference"].notna()).astype("Int64")
    return matches


def feature_names(matches):
    return matches.columns.drop(["Date", "Opponent", "Goals for", "Goals against", *TARGETS]).tolist()


def feature_correlations(matches, features, target):
    return matches[features].corrwith(matches[target].astype(float)).dropna().sort_values()
