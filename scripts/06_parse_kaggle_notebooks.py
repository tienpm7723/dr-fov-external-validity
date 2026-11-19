#!/usr/bin/env python
"""Parse pulled Kaggle notebooks (never executed): framework, models, input size, epochs, preprocessing,
split usage and reported metrics found in saved cell outputs."""
import json, os, re, sys, glob
import pandas as pd
K = sys.argv[1]
lst = pd.read_csv(os.path.join(K, "kernels_list.csv"))
MODELS = ["VGG16", "VGG19", "ResNet18", "ResNet34", "ResNet50", "ResNet101", "ResNet152", "ResNet50V2", "DenseNet121",
          "DenseNet169", "DenseNet201", "InceptionV3", "InceptionResNetV2", "Xception", "MobileNetV2", "MobileNetV3",
          "MobileNet", "EfficientNetB0", "EfficientNetB1", "EfficientNetB2", "EfficientNetB3", "EfficientNetB4",
          "EfficientNetB7", "EfficientNetV2", "ConvNeXt", "ViT", "vit_", "Swin", "DeiT", "NASNet", "AlexNet", "YOLO",
          "RandomForest", "SVC", "XGB", "LogisticRegression", "KNeighbors"]
rows = []
for r in lst.itertuples():
    d = os.path.join(K, "nb", r.ref.replace("/", "_"))
    files = [f for f in glob.glob(os.path.join(d, "*")) if not f.endswith("kernel-metadata.json")]
    if not files:
        continue
    src, outs = "", []
    f = files[0]
    if f.endswith(".ipynb"):
        nb = json.load(open(f))
        for c in nb.get("cells", []):
            s = "".join(c.get("source", [])) if isinstance(c.get("source"), list) else c.get("source", "")
            if c.get("cell_type") == "code":
                src += s + "\n"
                for o in c.get("outputs", []):
                    t = o.get("text") or (o.get("data", {}) or {}).get("text/plain") or ""
                    outs.append("".join(t) if isinstance(t, list) else t)
    else:
        src = open(f, errors="ignore").read()
    out = "\n".join(outs)
    low = src.lower()
    fw = []
    if re.search(r"import tensorflow|from tensorflow|import keras|from keras", src): fw.append("TF/Keras")
    if re.search(r"import torch|from torch", src): fw.append("PyTorch")
    if "fastai" in low: fw.append("fastai")
    if "ultralytics" in low: fw.append("ultralytics")
    models = sorted({m for m in MODELS if re.search(r"\b" + re.escape(m), src)})
    custom = bool(re.search(r"Conv2D\(|nn\.Conv2d\(", src)) and not any(m in src for m in ("weights='imagenet'", 'weights="imagenet"', "pretrained=True", "weights=models", "IMAGENET1K"))
    pretrained = bool(re.search(r"imagenet|pretrained=True|IMAGENET1K|\.DEFAULT", src, re.I))
    sizes = sorted(set(re.findall(r"(?:target_size|img_size|IMG_SIZE|image_size|Resize|input_shape)\s*[=(]\s*\(?\s*\[?\s*(\d{2,3})", src)))
    epochs = sorted(set(re.findall(r"\bepochs?\s*=\s*(\d+)", src, re.I)), key=int)
    prep = [k for k, pat in {"GaussianBlur/Ben": r"GaussianBlur|addWeighted", "CLAHE": r"CLAHE", "crop": r"crop_image|circle_crop|crop"}.items() if re.search(pat, src)]
    uses_test_dir = bool(re.search(r"['\"/]test['\"/]", src))
    resplit = bool(re.search(r"train_test_split|random_split|validation_split", src))
    # metric lines in outputs
    mlines = [l.strip() for l in out.splitlines() if re.search(r"test", l, re.I) and re.search(r"acc|auc|f1|loss", l, re.I)]
    mlines += [l.strip() for l in out.splitlines() if re.match(r"\s*accuracy\s+\d", l)]
    tail = mlines[-4:]
    rows.append({"ref": r.ref, "votes": r.totalVotes, "framework": "+".join(fw) or "?", "models": ",".join(models),
                 "custom_cnn": custom, "pretrained": pretrained, "img_size": ",".join(sizes), "epochs": ",".join(epochs),
                 "preproc": ",".join(prep), "uses_test_dir": uses_test_dir, "resplit": resplit,
                 "has_outputs": len(out) > 0, "reported_test_lines": " | ".join(t[:110] for t in tail)})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(K, "notebook_summary.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(df.drop(columns=["reported_test_lines"]).to_string(index=False))
print("\n=== reported test lines (top 30 by votes) ===")
for r in df.head(30).itertuples():
    print(f"\n[{r.votes}] {r.ref}: {r.reported_test_lines[:600]}")
