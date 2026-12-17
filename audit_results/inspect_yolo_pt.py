import torch

ckpt = torch.load("weights/best_yolo26.pt", map_location="cpu", weights_only=False)
print("Checkpoint keys:", list(ckpt.keys()))
print("Epoch:", ckpt.get("epoch"))
m = ckpt.get("model")
print("Model type:", type(m))
if hasattr(m, "names"):
    print("Classes (names):", m.names)
if hasattr(m, "yaml"):
    print("YAML config:", m.yaml)
if "train_args" in ckpt:
    ta = ckpt["train_args"]
    print("Train args:")
    for k in ["model", "data", "epochs", "imgsz", "batch", "lr0", "optimizer"]:
        print(f"  {k}: {ta.get(k)}")
