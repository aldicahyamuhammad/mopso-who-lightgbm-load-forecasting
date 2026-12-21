"""Writes the six manuscript figures as the separate files that IEEE Access asks for: RGB PNG (no alpha channel),
600 dpi, named muham1.png to muham6.png (first five letters of the first author's surname and the figure number).
Input: the PNGs written by fig_architecture.py and fig_final_layout.py (RGBA, fully opaque). The pixels are copied
unchanged. Usage: python -I export_submission_figures.py SOURCE_DIR OUTPUT_DIR"""
import sys, os
import numpy as np
from PIL import Image

ORDER = ["fig_architecture_v10.png", "fig_hv_column.png", "fig_tradeoff_plane_short.png", "fig_tolerance_short.png",
         "fig_shap_short.png", "fig_shap_local_short.png"]
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for k, name in enumerate(ORDER, 1):
    im = Image.open(os.path.join(src, name))
    a = np.asarray(im.convert("RGBA"))
    assert a[..., 3].min() == 255, f"{name} has transparent pixels"
    Image.fromarray(a[..., :3]).save(os.path.join(out, f"muham{k}.png"), dpi=(600, 600))
    print(f"muham{k}.png", im.size)
