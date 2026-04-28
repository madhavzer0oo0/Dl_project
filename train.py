import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Processor
from dataset import TorgoWav2VecDataset, TorgoMelDataset, wav2vec_collate_fn
from model import Wav2Vec2MultiTask, CNNMultiTaskBaseline
from utils import EarlyStopping, calculate_metrics

def train_one_epoch(model, dataloader, optimizer, criterion_cls, criterion_sev, device, alpha=0.5):
    model.train()
    total_loss = 0
    all_preds_cls = []
    all_preds_sev = []
    all_labels_cls = []
    all_labels_sev = []

    for batch in dataloader:
        optimizer.zero_grad()

        input_values = batch['input_values'].to(device)
        labels_cls = batch['label'].to(device)
        labels_sev = batch['severity'].to(device)

        logits_cls, scores_sev = model(input_values)

        loss_cls = criterion_cls(logits_cls, labels_cls)
        loss_sev = criterion_sev(scores_sev, labels_sev)

        # Multi-task loss
        loss = alpha * loss_cls + (1 - alpha) * loss_sev

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Store predictions for metrics
        preds_cls = torch.sigmoid(logits_cls).detach().cpu().numpy() >= 0.5
        all_preds_cls.extend(preds_cls.astype(int))
        all_preds_sev.extend(scores_sev.detach().cpu().numpy())
        
        all_labels_cls.extend(labels_cls.cpu().numpy())
        all_labels_sev.extend(labels_sev.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    metrics = calculate_metrics(all_labels_cls, all_preds_cls, all_labels_sev, all_preds_sev)
    
    return avg_loss, metrics

def validate(model, dataloader, criterion_cls, criterion_sev, device, alpha=0.5):
    model.eval()
    total_loss = 0
    all_preds_cls = []
    all_preds_sev = []
    all_labels_cls = []
    all_labels_sev = []

    with torch.no_grad():
        for batch in dataloader:
            input_values = batch['input_values'].to(device)
            labels_cls = batch['label'].to(device)
            labels_sev = batch['severity'].to(device)

            logits_cls, scores_sev = model(input_values)

            loss_cls = criterion_cls(logits_cls, labels_cls)
            loss_sev = criterion_sev(scores_sev, labels_sev)

            loss = alpha * loss_cls + (1 - alpha) * loss_sev
            total_loss += loss.item()

            preds_cls = torch.sigmoid(logits_cls).cpu().numpy() >= 0.5
            all_preds_cls.extend(preds_cls.astype(int))
            all_preds_sev.extend(scores_sev.cpu().numpy())
            
            all_labels_cls.extend(labels_cls.cpu().numpy())
            all_labels_sev.extend(labels_sev.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    metrics = calculate_metrics(all_labels_cls, all_preds_cls, all_labels_sev, all_preds_sev)
    
    return avg_loss, metrics

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load class weights
    weights_path = os.path.join(args.data_dir, 'class_weights.json')
    if os.path.exists(weights_path):
        with open(weights_path, 'r') as f:
            weights_dict = json.load(f)
        # Binary classification weight: weight for class 1
        pos_weight = torch.tensor([weights_dict.get('1', 1.0) / weights_dict.get('0', 1.0)], device=device)
    else:
        pos_weight = None

    # Datasets and Loaders
    if args.model_type == 'wav2vec2':
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        train_dataset = TorgoWav2VecDataset(os.path.join(args.data_dir, 'train.csv'), args.data_dir, processor, augment=True)
        val_dataset = TorgoWav2VecDataset(os.path.join(args.data_dir, 'val.csv'), args.data_dir, processor, augment=False)
        collate_fn = wav2vec_collate_fn
        model = Wav2Vec2MultiTask(freeze_feature_extractor=True).to(device)
    else:
        train_dataset = TorgoMelDataset(os.path.join(args.data_dir, 'train.csv'), args.data_dir)
        val_dataset = TorgoMelDataset(os.path.join(args.data_dir, 'val.csv'), args.data_dir)
        
        def mel_collate_fn(batch):
            # Mel spec dataset doesn't need dynamic padding if they are extracted from equal length chunks
            input_values = torch.stack([item['input_values'] for item in batch])
            labels = torch.stack([item['label'] for item in batch])
            severities = torch.stack([item['severity'] for item in batch])
            return {'input_values': input_values, 'label': labels, 'severity': severities}
            
        collate_fn = mel_collate_fn
        model = CNNMultiTaskBaseline().to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Loss and Optimizer
    criterion_cls = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_sev = nn.MSELoss()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # Early Stopping
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.checkpoint_dir, f'best_{args.model_type}.pt')
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, path=checkpoint_path)

    # Training Loop
    print("Starting training...")
    for epoch in range(args.epochs):
        train_loss, train_metrics = train_one_epoch(model, train_loader, optimizer, criterion_cls, criterion_sev, device, args.alpha)
        val_loss, val_metrics = validate(model, val_loader, criterion_cls, criterion_sev, device, args.alpha)
        
        print(f"Epoch [{epoch+1}/{args.epochs}]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | Train MAE: {train_metrics['mae']:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_metrics['accuracy']:.4f} | Val MAE:   {val_metrics['mae']:.4f}")
        
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Dysarthria Detection Model")
    parser.add_argument('--data_dir', type=str, default='dataset_processed', help='Path to processed dataset')
    parser.add_argument('--model_type', type=str, choices=['wav2vec2', 'cnn'], default='wav2vec2')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--alpha', type=float, default=0.5, help='Weight for classification loss (1-alpha for severity)')
    parser.add_argument('--patience', type=int, default=7, help='Early stopping patience')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    
    args = parser.parse_args()
    main(args)
