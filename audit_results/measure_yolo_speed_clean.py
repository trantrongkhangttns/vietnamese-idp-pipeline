import time, sys, os
import torch
import cv2
import numpy as np
from ultralytics import YOLO

weights_path = "weights/best_yolo26.pt"
img_path = "evaluation/set_b/hoadon1.jpg"
img_cv = cv2.imread(img_path)

print("=== BENCHMARK YOLO DETECTOR LATENCY ===", flush=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device available: {device}", flush=True)

model_gpu = YOLO(weights_path)
# Warmup 5 runs
print("Warming up GPU...", flush=True)
for _ in range(5):
    _ = model_gpu(img_cv, conf=0.35, verbose=False)

print("Running 30 GPU inferences...", flush=True)
times_gpu = []
for _ in range(30):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = model_gpu(img_cv, conf=0.35, verbose=False)[0]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    times_gpu.append((t1 - t0) * 1000)

speed_dict = res.speed
print(f"Ultralytics internal speed dict: {speed_dict}", flush=True)
print(f"Total internal speed: {sum(speed_dict.values()):.2f} ms", flush=True)
print(f"Wall-clock Python time (30 runs): Mean={np.mean(times_gpu):.2f} ms, Median={np.median(times_gpu):.2f} ms, Min={np.min(times_gpu):.2f} ms", flush=True)
