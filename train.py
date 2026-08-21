import os
import torch
from torch.utils.data import DataLoader
from src.utils.dataset import KLADataset
from src.models.nafnet import ParallelHybridNet
from src.losses.charbonnier import HybridLoss

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Executing on: {device}")
    
    # 1. Initialize Pipeline
    dataset = KLADataset(data_dir='sample_data', is_train=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    # C assumed as 3 for RGB. Change to 1 if images are grayscale.
    model = ParallelHybridNet(in_c=1, out_c=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = HybridLoss().to(device)
    
    start_epoch = 0
    checkpoint_path = 'weights/latest_checkpoint.pth'
    best_path = 'weights/best_model.pth'

    # 2. Spot Instance Auto-Resume Logic
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming safely from Epoch {start_epoch}")

    # 3. Training Loop
    for epoch in range(start_epoch, 30):
        model.train()
        epoch_loss = 0
        
        for noisy, clean, _ in loader:
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            
            output = model(noisy)
            loss = criterion(output, clean)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch} | Loss: {epoch_loss / len(loader):.5f}")
        
        # Strict Checkpointing
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, checkpoint_path)
        
        # Save a duplicate for inference testing
        torch.save(model.state_dict(), best_path)

if __name__ == '__main__':
    train()
