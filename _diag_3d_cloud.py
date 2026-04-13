"""Diagnose why material cloud appears below bottom in 3D visualization."""
import json, pathlib, re

NB = pathlib.Path(r"G:\bucket_pipeline_baseline\pipeline_depth_locked_transfer_spatial_detailed.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))

# ---- 1. Check what trace name is in cell 10 output ----
c10 = nb["cells"][10]
src10 = "".join(c10["source"])
print("=== CELL 10 source snippet (material cloud selection) ===")
for i, line in enumerate(src10.splitlines()):
    if "material_cloud" in line or "mat_cloud_name" in line or "mat_pts" in line:
        print(f"  {i:3d}: {line}")

print("\n=== CELL 10 outputs check ===")
for oi, o in enumerate(c10.get("outputs", [])):
    otype = o.get("output_type", "?")
    if otype == "display_data" or otype == "execute_result":
        for k in o.get("data", {}):
            val = "".join(o["data"][k]) if isinstance(o["data"][k], list) else str(o["data"][k])
            # look for material cloud in plotly json
            hits = re.findall(r'"name":\s*"(material cloud[^"]*)"', val)
            if hits:
                print(f"  output[{oi}] key={k}: trace_name = {hits}")
            if "material cloud" in val[:50000]:
                # find if calibrated
                if "(calibrated)" in val:
                    print(f"  output[{oi}] key={k}: FOUND 'material cloud (calibrated)'")
                else:
                    print(f"  output[{oi}] key={k}: FOUND 'material cloud' (RAW fallback!)")
    elif otype == "stream":
        txt = "".join(o.get("text", []))
        if "material" in txt.lower() or "saved:" in txt.lower():
            print(f"  output[{oi}] stream: {txt.strip()[:200]}")

# ---- 2. Check cell 8 calibration metrics from output ----
print("\n=== CELL 8 calibration output ===")
c8 = nb["cells"][8]
for oi, o in enumerate(c8.get("outputs", [])):
    if o.get("output_type") == "stream":
        txt = "".join(o.get("text", []))
        for line in txt.splitlines():
            if any(k in line for k in ["material height affine", "material seed", "material q50",
                                        "surface mode", "LOCKED FILL", "coverage"]):
                print(f"  {line}")

# ---- 3. Check saved metrics JSON if exists ----
import glob
for mf in glob.glob(r"G:\bucket_pipeline_baseline\depth_locked_transfer_outputs*\*material*\material_z_metrics.json"):
    print(f"\n=== {mf} ===")
    mdata = json.loads(pathlib.Path(mf).read_text(encoding="utf-8"))
    for k in ["raw_below_bottom_pixels", "raw_above_top_pixels",
              "corr_below_bottom_pixels", "corr_above_top_pixels",
              "q50_raw", "q50_corr", "scale", "offset"]:
        if k in mdata:
            print(f"  {k} = {mdata[k]}")

print("\nDone.")
