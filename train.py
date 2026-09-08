import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.KITTI_dataset import KITTIDataset
from src.point_net import PointNet
from src.pseudo_image import PseudoImage
from src.backbone import Backbone
from src.detection_head import DetectionHead
from src.point_pillars import PointPillars
from src.total_loss import TotalLoss
from src.generate_anchors import AnchorGenerator


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Running Training Pipeline on: {device} ---")

    # 1. Optimized DataLoader setup
    anchor_generator = AnchorGenerator(
        x_range=[0.0, 69.12],
        y_range=[-39.68, 39.68],
        z_center=-1.78, 
        sizes=[1.6, 3.9, 1.56], 
        rotations=[0, 1.5707], 
        grid_shape=(496, 432),
        device=device
    ).generate_anchors()

    # Load dataset to CPU first, then transfer tensors per batch to avoid CUDA issues
    train_dataset = KITTIDataset(anchor_generator, data_dir='.\\data', mode='train', device='cpu')
    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=1, 
        shuffle=True,
        num_workers=4,    # Parallel CPU processing
    )

    # 2. Model components initialization
    point_net = PointNet(in_features=9, out_features=64)
    pseudo_image = PseudoImage(in_channels=64, grid_x=432, grid_y=496)
    backbone = Backbone(in_channels=64, out_channels=[64, 128, 256], upsample_channels=128)
    head = DetectionHead(in_channels=384, num_anchors_per_cell=2, num_classes=1)

    point_pillar_model = PointPillars(point_net, pseudo_image, backbone, head).to(device)

    # 3. Loss & Optimizer Setup
    total_loss_fn = TotalLoss(class_weight=1.0, offset_weights=2.0, direction_weights=0.2).to(device)
    optimizer = torch.optim.AdamW(point_pillar_model.parameters(), lr=0.003, weight_decay=0.01)

    # Checkpoint setup
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    latest_ckpt_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')

    start_epoch = 1
    num_epochs = 150

    # Auto-resume from checkpoint if present
    if os.path.exists(latest_ckpt_path):
        print(f"\nFound existing checkpoint at '{latest_ckpt_path}'. Resuming training...")
        ckpt = torch.load(latest_ckpt_path, map_location=device)
        point_pillar_model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'epoch' in ckpt:
            start_epoch = ckpt['epoch'] + 1
        else:
            start_epoch = 1
        print(f"Resumed from Epoch {start_epoch - 1}.")

    # 4. Training Loop
    point_pillar_model.train()

    for epoch in range(start_epoch, num_epochs + 1):
        epoch_loss = 0.0
        valid_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{num_epochs}]")
        
        for sample in pbar:
            pillar, coords, gt_boxes, anchors, labels, matched_GT_indices = sample
            
            # Skip empty frames dynamically without storing them
            if gt_boxes.shape[1] == 0:
                continue
                
            pillar = pillar.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)
            gt_boxes = gt_boxes.to(device, non_blocking=True)
            anchors = anchors.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            matched_GT_indices = matched_GT_indices.to(device, non_blocking=True)

            optimizer.zero_grad()
            
            pred_class, pred_offsets, pred_direction = point_pillar_model(pillar, coords)
            
            total_loss = total_loss_fn(
                pred_class, labels, anchors, pred_offsets, 
                gt_boxes, matched_GT_indices, pred_direction
            )
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(point_pillar_model.parameters(), max_norm=10.0)
            optimizer.step()
            
            epoch_loss += total_loss.item()
            valid_batches += 1
            pbar.set_postfix({"Loss": f"{total_loss.item():.4f}"})

        avg_epoch_loss = epoch_loss / max(1, valid_batches)

        # SAVE CHECKPOINT AT THE END OF EVERY EPOCH
        state = {
            'epoch': epoch,
            'model_state_dict': point_pillar_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_epoch_loss
        }
        
        # Save current epoch checkpoint
        epoch_ckpt_path = os.path.join(checkpoint_dir, f'point_pillar_epoch_{epoch:02d}.pth')
        torch.save(state, epoch_ckpt_path)
        
        # Also update the latest checkpoint reference
        torch.save(state, latest_ckpt_path)

    # Save final complete model weights after all epochs finish
    final_path = 'point_pillar_model.pth'
    torch.save(point_pillar_model.state_dict(), final_path)
    print(f"\nTraining completed! Final model successfully saved to {final_path}")


if __name__ == '__main__':
    main()