import os
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Processor
from dataset import TorgoWav2VecDataset, TorgoMelDataset, wav2vec_collate_fn
from model import Wav2Vec2MultiTask, CNNMultiTaskBaseline
from utils import calculate_metrics, plot_confusion_matrix

def evaluate(model, dataloader, device):
    model.eval()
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

            preds_cls = torch.sigmoid(logits_cls).cpu().numpy() >= 0.5
            all_preds_cls.extend(preds_cls.astype(int))
            all_preds_sev.extend(scores_sev.cpu().numpy())
            
            all_labels_cls.extend(labels_cls.cpu().numpy())
            all_labels_sev.extend(labels_sev.cpu().numpy())

    metrics = calculate_metrics(all_labels_cls, all_preds_cls, all_labels_sev, all_preds_sev)
    
    return metrics, all_labels_cls, all_preds_cls, all_labels_sev, all_preds_sev

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")

    # Datasets and Loaders
    if args.model_type == 'wav2vec2':
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        test_dataset = TorgoWav2VecDataset(os.path.join(args.data_dir, 'test.csv'), args.data_dir, processor, augment=False)
        collate_fn = wav2vec_collate_fn
        model = Wav2Vec2MultiTask(freeze_feature_extractor=True).to(device)
    else:
        test_dataset = TorgoMelDataset(os.path.join(args.data_dir, 'test.csv'), args.data_dir)
        def mel_collate_fn(batch):
            input_values = torch.stack([item['input_values'] for item in batch])
            labels = torch.stack([item['label'] for item in batch])
            severities = torch.stack([item['severity'] for item in batch])
            return {'input_values': input_values, 'label': labels, 'severity': severities}
        collate_fn = mel_collate_fn
        model = CNNMultiTaskBaseline().to(device)

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Load Model Checkpoint
    checkpoint_path = args.checkpoint_path
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Loaded checkpoint from {checkpoint_path}")

    # Evaluate
    print("Running evaluation on test set...")
    metrics, labels_cls, preds_cls, _, _ = evaluate(model, test_loader, device)
    
    print("\n--- Test Set Results ---")
    print("Classification Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print("\nSeverity Regression Metrics:")
    print(f"  MAE:       {metrics['mae']:.4f}")
    print(f"  QWK:       {metrics['qwk']:.4f}")
    print("------------------------\n")

    # Save Confusion Matrix
    os.makedirs(args.results_dir, exist_ok=True)
    cm_path = os.path.join(args.results_dir, f'confusion_matrix_{args.model_type}.png')
    plot_confusion_matrix(labels_cls, preds_cls, classes=['Normal', 'Dysarthric'], 
                          title=f'Confusion Matrix ({args.model_type})', save_path=cm_path)
    print(f"Saved confusion matrix to {cm_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Dysarthria Detection Model")
    parser.add_argument('--data_dir', type=str, default='dataset_processed', help='Path to processed dataset')
    parser.add_argument('--model_type', type=str, choices=['wav2vec2', 'cnn'], default='wav2vec2')
    parser.add_argument('--checkpoint_path', type=str, default='checkpoints/best_wav2vec2.pt')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--results_dir', type=str, default='results')
    
    args = parser.parse_args()
    main(args)
