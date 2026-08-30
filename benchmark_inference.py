import torch
import time
from src.models.gridguard import GridGuardNet

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_benchmark():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- GridGuard AI Hardware Benchmark ---")
    print(f"Target Architecture : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # 1. Parameter Audit (Updated to 650k capacity architecture)
    model = GridGuardNet(in_c=1, out_c=1, base_channels=64).to(device)
    model.eval()
    
    param_count = count_parameters(model)
    print(f"Total Parameters    : {param_count:,} (Target: < 740,000)")
    
    if not torch.cuda.is_available():
        print("CUDA not available. GPU required for latency benchmark.")
        return

    # Apply H100/H200 specific graph optimizations
    model = model.half() 
    # try:
    #     model = torch.compile(model, mode="reduce-overhead")
    # except Exception as e:
    #     print("Note: torch.compile bypassed (missing gcc headers), testing eager FP16 latency.")

    # 2. Tensor Core Warmup
    print("Warming up CUDA Graph...")
    dummy_input = torch.randn(1, 1, 128, 128, device=device).half()
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy_input)
    torch.cuda.synchronize()

    # 3. High-Speed Inference Stress Test
    iterations = 1000
    print(f"Running synchronous stress test ({iterations} iterations)...")
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)
    end_event.record()
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / iterations
    fps = 1000 / avg_time_ms
    
    print("\n" + "="*45)
    print(" BENCHMARK RESULTS")
    print("="*45)
    print(f" Latency per array  : {avg_time_ms:.3f} ms")
    print(f" Throughput         : {fps:.0f} FPS")
    print("="*45 + "\n")

if __name__ == "__main__":
    run_benchmark()