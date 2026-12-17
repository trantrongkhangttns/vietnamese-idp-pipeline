import pandas as pd
import ast
import os

df = pd.read_csv("mcocr_raw_data/mcocr_train_df.csv").set_index("img_id")

# Let's inspect images in val that have >= 2 ADDRESS boxes
val_lbl_dir = "dataset/labels/val"
multi_addr_imgs = []
for f in sorted(os.listdir(val_lbl_dir)):
    if f.startswith("mcocr_public_") and f.endswith(".txt"):
        stem = f.replace(".txt", ".jpg")
        lines = open(os.path.join(val_lbl_dir, f)).readlines()
        addr_lines = [l for l in lines if l.startswith("1 ")]
        if len(addr_lines) >= 2:
            multi_addr_imgs.append((stem, len(addr_lines)))

print(f"Total val images with >= 2 ADDRESS boxes: {len(multi_addr_imgs)}")
print("First 10 examples:")
for stem, cnt in multi_addr_imgs[:10]:
    if stem in df.index:
        row = df.loc[stem]
        lbls = str(row["anno_labels"]).split("|||")
        txts = str(row["anno_texts"]).split("|||")
        polys = ast.literal_eval(row["anno_polygons"])
        print(f"\n--- {stem} (ADDRESS box count = {cnt}) ---")
        for l, t, p in zip(lbls, txts, polys):
            if l == "ADDRESS":
                b = p.get("bbox", [])
                print(f"  [Dòng ADDRESS]: '{t}' | bbox={b}")
