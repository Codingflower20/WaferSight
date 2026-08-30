import argparse
import os
import time
import torch
import numpy as np
from PIL import Image
from src.models.gridguard import GridGuardNet

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    
    model = GridGuardNet(in_c=1, out_c=1).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()
    
    if args.fp16 and torch.cuda.is_available():
        model = model.half()
    if args.compile and torch.cuda.is_available():
        model = torch.compile(model, mode="reduce-overhead")

    files = [f for f in os.listdir(args.input_dir) if f.endswith('.npy')]

    # GPU Warmup (Do not count towards latency score)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        with torch.no_grad():
            for _ in range(5):
                dummy = torch.randn(1, 1, 128, 128, device=device)
                if args.fp16: dummy = dummy.half()
                _ = model(dummy)
        torch.cuda.synchronize()

    inference_times = []

    with torch.no_grad():
        for filename in files:
            filepath = os.path.join(args.input_dir, filename)
            
            arr = np.load(filepath).astype(np.float32)
            if arr.ndim == 2: arr = np.expand_dims(arr, axis=(0, 1))
            elif arr.ndim == 3: arr = np.expand_dims(arr, axis=0)
                
            tensor_in = torch.from_numpy(arr).to(device)
            if args.fp16 and torch.cuda.is_available():
                tensor_in = tensor_in.half()
            
            # --- STRICT TIMING ---
            if torch.cuda.is_available(): torch.cuda.synchronize()
            start_time = time.perf_counter()
            
            output = model(tensor_in)
            output = torch.clamp(output, 0.0, 1.0)
            
            if torch.cuda.is_available(): torch.cuda.synchronize()
            end_time = time.perf_counter()
            # --- END TIMING ---
            
            inference_times.append(end_time - start_time)
            
            out_arr = output.squeeze().cpu().numpy().astype(np.float32)
            out_path = os.path.join(args.output_dir, filename)
            np.save(out_path, out_arr)

            if args.save_preview:
                preview = np.clip(out_arr * 255.0, 0, 255).astype(np.uint8)
                Image.fromarray(preview, mode='L').save(os.path.join(args.output_dir, filename.replace('.npy', '.png')))
            
    if inference_times:
        avg_ms = np.mean(inference_times) * 1000
        med_ms = np.median(inference_times) * 1000
        print(f"Throughput metrics: Average = {avg_ms:.2f} ms/image | Median = {med_ms:.2f} ms/image")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--weights', type=str, default='./weights/model_best.pt')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--save_preview', action='store_true')
    args = parser.parse_args()
    main(args)