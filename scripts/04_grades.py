#!/usr/bin/env python
"""Join APTOS 2019 grades (0-4) to the local files; check the binarisation; tabulate grades by split
and by acquisition stratum."""
import os, sys
import pandas as pd
out = sys.argv[1]
g = pd.read_csv(os.path.join(out, "external/aptos_labels/train.csv"))
f = pd.read_csv(os.path.join(out, "results/eda/features_all.csv"))
s = pd.read_csv(os.path.join(out, "results/eda/acquisition_strata.csv"))[["file", "frame_shape", "stratum"]]
f = f.merge(s, on="file").merge(g.rename(columns={"id_code": "image_id", "diagnosis": "grade"}), on="image_id", how="left")
print("unmatched:", f.grade.isna().sum(), "of", len(f))
print(pd.crosstab(f.label_name, f.grade))
assert ((f.label == 1) == (f.grade >= 1)).all(), "binarisation rule violated"
print("binarisation rule (No_DR = grade 0, DR = grades 1-4) holds for all images")
t = pd.crosstab([f.split], f.grade, margins=True)
print(t)
print(pd.crosstab([f.split, f.stratum], f.grade))
f[["split", "file", "image_id", "label", "grade", "frame_shape", "stratum"]].to_csv(
    os.path.join(out, "results/eda/image_metadata.csv"), index=False)
t.to_csv(os.path.join(out, "results/eda/grade_by_split.tsv"), sep="\t")
