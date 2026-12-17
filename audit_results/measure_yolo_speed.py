import time
import torch
import cv2
import numpy as np
from ultralytics import YOLO

weights_path = "weights/best_yolo26.pt"
img_path = "evaluation/set_b/hoadon1.jpg"
img_cv = cv2.imread(img_path)

print("=== BENCHMARK YOLO DETECTOR LATENCY ===")
print("Device available:", "cuda:0" if torch.cuda.is_available() else "cpu")

# 1. GPU benchmark
if torch.cuda.is_available():
    model_gpu = YOLO(weights_path)
    # Warmup 5 runs
    for _ in range(5):
        _ = model_gpu(img_cv, conf=0.35, verbose=False)
    
    # 50 runs with torch.cuda.synchronize()
    times_gpu = []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model_gpu(img_cv, conf=0.35, verbose=False)[0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_gpu.append((t1 - t0) * 1000) # ms
    
    speed_dict = res.speed # preprocess, inference, postprocess
    print(f"GPU (CUDA) Ultralytics internal speed dict: {speed_dict}")
    print(f"GPU (CUDA) Wall-clock time (50 runs): Mean={np.mean(times_gpu):.2f} ms, Median={np.median(times_gpu):.2f} ms, Min={np.min(times_gpu):.2f} ms")

# 2. CPU benchmark
model_cpu = YOLO(weights_path)
model_cpu.to('cpu')
for _ in range(3):
    _ = model_cpu(img_cv, conf=0.35, verbose=False, device='cpu')

times_cpu = []
for _ in range(20):
    t0 = time.perf_counter()
    res_cpu = model_cpu(img_cv, conf=0.35, verbose=False, device='cpu')[0]
    t1 = time.perf_counter()
    times_cpu.append((t1 - t0) * 1000)

print(f"CPU Ultralytics internal speed dict: {res_cpu.speed}")
print(f"CPU Wall-clock time (20 runs): Mean={np.mean(times_cpu):.2f} ms, Median={np.median(times_cpu):.2f} ms, Min={np.min(times_cpu):.2f} ms")
