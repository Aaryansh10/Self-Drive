# label_signs.py
# usage: python3 sign_labeling.py <json_dir> <image_dir>
# keys:  r=real  u=unknown  s=skip (leave unlabeled for now)  q=quit
#
# For every "sign" rectangle that has no attributes.authentic yet, shows the
# sign (outlined in green, with some context) and writes your answer back
# into that shape's "attributes" in the JSON:
#     "attributes": {"authentic": "real"}      or      {"authentic": "unknown"}
# Safe to re-run: already-labeled signs are skipped.
# Back up your label folder before the first run.

import json
import sys
from pathlib import Path, PureWindowsPath

import cv2

LABELED = ("real", "unknown")

json_dir, img_dir = Path(sys.argv[1]), Path(sys.argv[2])

for jp in sorted(json_dir.glob("*.json")):
    d = json.load(open(jp))
    # PureWindowsPath handles both "\" and "/" separators in imagePath
    img_path = img_dir / PureWindowsPath(d["imagePath"]).name
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[skip] image not found: {img_path}")
        continue

    H, W = img.shape[:2]
    signs = [s for s in d["shapes"]
             if s["label"] == "sign" and s["shape_type"] == "rectangle"]
    n_signs = len(signs)
    changed = False

    for i, s in enumerate(signs, start=1):
        if s.get("attributes", {}).get("authentic") in LABELED:
            continue

        xs = [p[0] for p in s["points"]]
        ys = [p[1] for p in s["points"]]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        pad = 0.4 * max(x2 - x1, y2 - y1)            # a bit of context around the sign

        vis = img.copy()
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)  # current sign
        crop = vis[int(max(0, y1 - pad)):int(min(H, y2 + pad)),
                   int(max(0, x1 - pad)):int(min(W, x2 + pad))]
        crop = cv2.resize(crop, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)

        title = f"{jp.name}  sign {i}/{n_signs}  r=real u=unknown s=skip q=quit"
        cv2.imshow(title, crop)
        k = chr(cv2.waitKey(0) & 0xFF)
        cv2.destroyAllWindows()

        if k == "q":
            if changed:
                json.dump(d, open(jp, "w"), indent=2)
            sys.exit()
        if k in ("r", "u"):
            s.setdefault("attributes", {})["authentic"] = "real" if k == "r" else "unknown"
            changed = True

    if changed:
        json.dump(d, open(jp, "w"), indent=2)

print("Done.")