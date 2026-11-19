import json, glob, os, re, sys
import pandas as pd
K = sys.argv[1]
s = pd.read_csv(os.path.join(K, "notebook_summary.tsv"), sep="\t")
fam = {"Custom CNN (scratch)": lambda r: r.custom_cnn, "VGG16": "VGG16", "VGG19": "VGG19", "ResNet18": "ResNet18",
       "ResNet50": "ResNet50", "ResNet101/152": r"ResNet1[05]", "DenseNet121": "DenseNet121", "DenseNet169/201": r"DenseNet(169|201)",
       "InceptionV3": "InceptionV3", "Xception": "Xception", "MobileNet(V1/V2/V3)": "MobileNet", "EfficientNetB0": "EfficientNetB0",
       "EfficientNetB1-B7": r"EfficientNetB[1-7]", "ViT": r"\bViT|vit_", "AlexNet": "AlexNet", "ConvNeXt": "ConvNeXt", "NASNet": "NASNet",
       "Classical ML (RF/SVC/KNN/LR)": r"RandomForest|SVC|KNeighbors|LogisticRegression"}
rows = []
for k, v in fam.items():
    m = s.apply(v, axis=1) if callable(v) else s.models.fillna("").str.contains(v, regex=True)
    rows.append({"family": k, "n_notebooks": int(m.sum()), "votes_sum": int(s.votes[m].sum()),
                 "top_notebook": s.ref[m].iloc[0] if m.any() else "", "top_votes": int(s.votes[m].iloc[0]) if m.any() else 0})
f = pd.DataFrame(rows).sort_values("votes_sum", ascending=False)
f.to_csv(os.path.join(K, "architecture_frequency.tsv"), sep="\t", index=False)
print(f.to_string(index=False))
print("\n=== markdown result claims ===")
for nbf in glob.glob(os.path.join(K, "nb", "*", "*.ipynb")):
    nb = json.load(open(nbf))
    for c in nb["cells"]:
        if c.get("cell_type") != "markdown": continue
        t = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for line in t.splitlines():
            if re.search(r"\d{2}(\.\d+)?\s*%|accuracy\s*(of|:|=)\s*0?\.\d", line, re.I) and re.search(r"acc|auc|f1|precision|recall", line, re.I):
                print(f"{os.path.basename(os.path.dirname(nbf))[:55]:55s} | {line.strip()[:150]}")
