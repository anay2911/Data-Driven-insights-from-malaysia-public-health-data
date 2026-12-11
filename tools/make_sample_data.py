"""Generate synthetic sample datasets for the public repository.

The real FitTrackr datasets are derived from NHMS individual-level respondent
records. Those are not redistributable and are kept out of version control.
This script builds stand-in files with an identical schema so that anyone
cloning the repository can run the dashboard end to end.

Method: every synthetic row is assembled by drawing each column independently
from the real column's observed values. For the modelling dataset the draws are
conditioned on the risk label, so the predictors keep a plausible relationship
with the target while no real respondent's record is reproduced - the joint
structure that would make a row identifiable is destroyed by construction.
Real respondent identifiers are discarded and replaced with synthetic ones.

Standard library only, so it runs anywhere without installing dependencies.

Usage:
    python tools/make_sample_data.py
"""

import csv
import os
import random
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.join(BASE_DIR, "data")
SAMPLE_DIR = os.path.join(BASE_DIR, "data", "sample")

N_ROWS = 400
TARGET_COL = "Metabolic_Health_Risk"
ID_COL = "ID"
SEED = 42


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def column_pools(rows, fieldnames):
    """Observed non-empty values per column, plus each column's blank rate."""
    pools, blank_rates = {}, {}
    total = len(rows) or 1
    for col in fieldnames:
        values = [r[col] for r in rows if r[col] not in ("", None)]
        pools[col] = values
        blank_rates[col] = 1 - (len(values) / total)
    return pools, blank_rates


def draw_row(pools, blank_rates, fieldnames, rng):
    row = {}
    for col in fieldnames:
        pool = pools[col]
        if not pool or rng.random() < blank_rates[col]:
            row[col] = ""
        else:
            row[col] = rng.choice(pool)
    return row


def synth_id(rng):
    return f"SYN{rng.randrange(10**8, 10**9)}"


def build_unconditional(rows, fieldnames, n, rng):
    cols = [c for c in fieldnames if c != ID_COL]
    pools, blank_rates = column_pools(rows, cols)
    out = []
    for _ in range(n):
        row = draw_row(pools, blank_rates, cols, rng)
        row[ID_COL] = synth_id(rng)
        out.append(row)
    return out


def build_conditional(rows, fieldnames, n, rng, target):
    """Draw within each label group so the target keeps usable signal."""
    cols = [c for c in fieldnames if c not in (ID_COL, target)]
    labels = [r[target] for r in rows if r[target] not in ("", None)]

    groups = {}
    for label in set(labels):
        subset = [r for r in rows if r[target] == label]
        groups[label] = column_pools(subset, cols)

    out = []
    for _ in range(n):
        label = rng.choice(labels)
        pools, blank_rates = groups[label]
        row = draw_row(pools, blank_rates, cols, rng)
        row[ID_COL] = synth_id(rng)
        row[target] = label
        out.append(row)
    return out


def main():
    rng = random.Random(SEED)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    # --- Dashboard dataset (descriptive views) ---
    fields, rows = read_csv(os.path.join(REAL_DIR, "FitTrackr_Dashboard.csv"))
    sample = build_unconditional(rows, fields, N_ROWS, rng)
    write_csv(os.path.join(SAMPLE_DIR, "FitTrackr_Dashboard.csv"), fields, sample)
    print(f"FitTrackr_Dashboard.csv      {len(rows):>5} real -> {len(sample)} synthetic")

    # --- Modelling dataset (risk classifier) ---
    fields, rows = read_csv(os.path.join(REAL_DIR, "FitTrackr_WEKA_Ready.csv"))
    sample = build_conditional(rows, fields, N_ROWS, rng, TARGET_COL)
    write_csv(os.path.join(SAMPLE_DIR, "FitTrackr_WEKA_Ready.csv"), fields, sample)
    print(f"FitTrackr_WEKA_Ready.csv     {len(rows):>5} real -> {len(sample)} synthetic")

    # --- Facility dataset: public business listings, no personal data ---
    name = "xMap_Fitness_Facilities_Cleaned.csv"
    shutil.copyfile(os.path.join(REAL_DIR, name), os.path.join(SAMPLE_DIR, name))
    _, facilities = read_csv(os.path.join(SAMPLE_DIR, name))
    print(f"{name}  {len(facilities):>5} copied (public business listings)")


if __name__ == "__main__":
    main()
