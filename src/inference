import os
import argparse
import torch
import torchvision.io as io
from utils.dataset import KLADataset
from torch.utils.data import DataLoader
from src.models.nafnet import ParallelHybridNet
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    
    dataset = KLADataset(data_dir=args.input_dir.replace('/NoisyLR', ''), is_train=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    model = ParallelHybridNet(in_c=1, out_c=1).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    
    with torch.no_grad():
        for noisy, filename in loader:
            noisy = noisy.to(device)
            
            # Forward pass
            restored = model(noisy)
            
            # Terminal Guardrail: Strictly bounds outputs for KLA evaluation engine
            restored = torch.clamp(restored, 0.0, 1.0)
            
            # Save format
            restored_uint8 = (restored.squeeze(0).cpu() * 255).byte()
            out_path = os.path.join(args.output_dir, filename[0])
            io.write_png(restored_uint8, out_path)
            
    print(f"🎯 Execution pass finalized. Output images saved to {args.output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--weights', type=str, required=True)
    args = parser.parse_args()
    main(args)
