import os
import sys
import logging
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


# ---------------------------------------------------------------------------
# Setup File Logging (Captures terminal output to training_run.log)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("training_run.log"),
        logging.StreamHandler(sys.stdout)
    ]
)


def save_checkpoint(path, model, optimizer, epoch, loss):
    """Saves complete training state to resume seamlessly if interrupted."""
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(state, path)
    logging.info(f"Checkpoint successfully saved to {path}")


def main():
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"--- Starting Full Training Pipeline on: {device} ---")

    # 1. Dataset & DataLoader Config (CPU workers for stable GPU throughput)
    train_dataset = KITTIDataset(data_dir='.\\data', mode='train', device='cpu')
    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=2,          # Standard batch size for single-GPU training
        shuffle=True, 
        num_workers=4,         # Parallel CPU loading
        pin_memory=True
    )

    # 2. Model & Loss Initialization
    point_net = PointNet(in_features=9, out_features=64)
    pseudo_image = PseudoImage(in_channels=64, grid_x=432, grid_y=496)
    backbone = Backbone(in_channels=64, out_channels=[64, 128, 256], upsample_channels=128)
    head = DetectionHead(in_channels=384, num_anchors_per_cell=2, num_classes=1)

    point_pillar_model = PointPillars(point_net, pseudo_image, backbone, head).to(device)

    total_loss_fn = TotalLoss(class_weight=1.0, offset_weights=2.0, direction_weights=0.2).to(device)
    optimizer = torch.optim.AdamW(point_pillar_model.parameters(), lr=0.003, weight_decay=0.01)

    # 3. Resume Checkpoint Logic
    start_epoch = 1
    total_epochs = 80
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    latest_ckpt_path = os.path.join(checkpoint_dir, "latest_model.pth")

    if os.path.exists(latest_ckpt_path):
        logging.info(f"Found existing checkpoint at {latest_ckpt_path}. Resuming training...")
        checkpoint = torch.load(latest_ckpt_path, map_location=device)
        point_pillar_model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        logging.info(f"Resumed successfully from Epoch {start_epoch - 1}")

    # 4. Training Loop
    best_loss = float('inf')

    try:
        for epoch in range(start_epoch, total_epochs + 1):
            point_pillar_model.train()
            epoch_loss = 0.0
            valid_batches = 0

            pbar = tqdm(train_loader, desc=f"Epoch [{epoch:02d}/{total_epochs}]", unit="batch")

            for sample in pbar:
                pillar, coords, gt_boxes, anchors, labels, matched_GT_indices = sample

                # Skip frames without objects to stabilize target gradients
                if gt_boxes.shape[1] == 0:
                    continue

                # Transfer tensors to GPU
                pillar = pillar.to(device, non_blocking=True)
                coords = coords.to(device, non_blocking=True)
                gt_boxes = gt_boxes.to(device, non_blocking=True)
                anchors = anchors.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                matched_GT_indices = matched_GT_indices.to(device, non_blocking=True)

                optimizer.zero_grad()

                # Forward Pass
                pred_class, pred_offsets, pred_direction = point_pillar_model(pillar, coords)

                # Loss computation
                total_loss = total_loss_fn(
                    pred_class, labels, anchors, pred_offsets, 
                    gt_boxes, matched_GT_indices, pred_direction
                )

                # Backward Pass & Gradient Clipping
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(point_pillar_model.parameters(), max_norm=10.0)
                optimizer.step()

                loss_val = total_loss.item()
                epoch_loss += loss_val
                valid_batches += 1

                pbar.set_postfix({"Loss": f"{loss_val:.4f}"})

            # Calculate mean epoch loss
            mean_loss = epoch_loss / max(1, valid_batches)
            logging.info(f"Epoch [{epoch:02d}/{total_epochs}] Finished - Mean Loss: {mean_loss:.4f}")

            # Save Latest Checkpoint (Every Epoch)
            save_checkpoint(latest_ckpt_path, point_pillar_model, optimizer, epoch, mean_loss)

            # Save Epoch Checkpoint (Every 5 Epochs)
            if epoch % 5 == 0:
                epoch_ckpt_path = os.path.join(checkpoint_dir, f"point_pillar_epoch_{epoch:02d}.pth")
                save_checkpoint(epoch_ckpt_path, point_pillar_model, optimizer, epoch, mean_loss)

            # Save Best Model Checkpoint
            if mean_loss < best_loss:
                best_loss = mean_loss
                best_ckpt_path = os.path.join(checkpoint_dir, "best_model.pth")
                save_checkpoint(best_ckpt_path, point_pillar_model, optimizer, epoch, mean_loss)

    except KeyboardInterrupt:
        logging.warning("\nTraining manually interrupted! Saving current weights before exit...")
        save_checkpoint(os.path.join(checkpoint_dir, "interrupted_model.pth"), point_pillar_model, optimizer, epoch, epoch_loss)
    except Exception as e:
        logging.error(f"\nUnhandled error occurred during training: {str(e)}", exc_info=True)
        save_checkpoint(os.path.join(checkpoint_dir, "crash_recovery_model.pth"), point_pillar_model, optimizer, epoch, epoch_loss)


if __name__ == '__main__':
    main()