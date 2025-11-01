# ----- Step 1: imports -----
import json
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

# ----- Step 2: CLI args -----
parser = argparse.ArgumentParser(description="PLEBC Mixed File Handling Challenge")
parser.add_argument("--data_dir", required=True, help="Path to data folder")
parser.add_argument("--outdir", required=True, help="Path to outputs folder")
args = parser.parse_args()

data_dir = Path(args.data_dir)
outdir = Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)

# ----- Step 3: locate files (don’t hardcode names) -----
json_file = next(data_dir.glob("*.json"))
csv_file  = next(data_dir.glob("*.csv"))
img_file  = next(data_dir.glob("*.png"))

# ----- Step 4: read config -----
with open(json_file, "r", encoding="utf-8") as f:
    config = json.load(f)

scale_factor = float(config.get("scale_factor", 1.0))
thr_high = float(config.get("thresholds", {}).get("high", float("inf")))

# ----- Step 5: load & clean CSV -----
# skip malformed rows; coerce numeric; drop rows missing essentials
df = pd.read_csv(csv_file, on_bad_lines="skip")

# try to map common column names
def pick(cols, *candidates):
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in cols: return cand
        if cand.lower() in lower: return lower[cand.lower()]
    return None

x_col = pick(df.columns, "x", "pixel_x")
y_col = pick(df.columns, "y", "pixel_y")
v_col = pick(df.columns, "value", "reading", "val")
id_col = pick(df.columns, "id", "sensor_id", "sensor")

for c in (x_col, y_col, v_col):
    if c is None:
        raise ValueError("CSV missing required columns (need x, y, value or equivalents).")
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=[x_col, y_col, v_col])

# ----- Step 6: compute value_scaled & anomalies -----
df["value_scaled"] = df[v_col] * scale_factor
df["is_anomaly"] = df["value_scaled"] > thr_high

# ----- Step 7: draw overlay on background image -----
img = Image.open(img_file).convert("RGBA")
draw = ImageDraw.Draw(img)

# choose dot radius relative to image size
r = max(2, min(img.size) // 200)

def draw_pt(x, y, color):
    draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

W, H = img.size
for _, row in df.iterrows():
    x, y = float(row[x_col]), float(row[y_col])
    # skip off-canvas points
    if x < 0 or y < 0 or x >= W or y >= H:
        continue
    color = (255, 0, 0, 255) if row["is_anomaly"] else (0, 0, 0, 255)
    draw_pt(x, y, color)

# ----- Step 8: export files -----
processed_name = config.get("output", {}).get("processed_image", "output_overlay.png")
anoms_name     = config.get("output", {}).get("anomalies_json", "anomalies.json")
summary_name   = config.get("output", {}).get("summary_csv", "summary.csv")

# save image
img.save(outdir / processed_name)

# anomalies.json
export_cols = [c for c in [id_col, x_col, y_col, v_col, "value_scaled", "is_anomaly"] if c]
df[df["is_anomaly"]][export_cols].to_json(outdir / anoms_name, orient="records", indent=2)

# summary.csv
summary = {
    "total_rows_csv": [len(pd.read_csv(csv_file, on_bad_lines="skip"))],
    "valid_rows_after_cleaning": [len(df)],
    "anomalies_count": [int(df["is_anomaly"].sum())],
    "scale_factor": [scale_factor],
    "threshold_high": [thr_high],
    "value_min": [float(df[v_col].min()) if len(df) else None],
    "value_max": [float(df[v_col].max()) if len(df) else None],
    "value_scaled_min": [float(df["value_scaled"].min()) if len(df) else None],
    "value_scaled_max": [float(df["value_scaled"].max()) if len(df) else None],
}
pd.DataFrame(summary).to_csv(outdir / summary_name, index=False)

print("Done.")
print(f"Overlay: {outdir / processed_name}")
print(f"Anomalies: {outdir / anoms_name}")
print(f"Summary: {outdir / summary_name}")
