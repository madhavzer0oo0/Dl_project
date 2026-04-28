import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, mean_absolute_error, confusion_matrix, cohen_kappa_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=7, verbose=False, delta=0, path='best_model.pt', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

def calculate_metrics(y_true_cls, y_pred_cls, y_true_sev, y_pred_sev):
    """
    Calculates classification and regression metrics.
    
    y_true_cls: actual binary labels (0 or 1)
    y_pred_cls: predicted binary labels (0 or 1)
    y_true_sev: actual severity scores (continuous or 0-3)
    y_pred_sev: predicted severity scores (continuous)
    """
    # Classification Metrics
    acc = accuracy_score(y_true_cls, y_pred_cls)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true_cls, y_pred_cls, average='binary', zero_division=0)
    
    # Severity Metrics (Regression)
    mae = mean_absolute_error(y_true_sev, y_pred_sev)
    
    # For QWK, we need discrete classes. We round the regression output to nearest int [0, 3].
    y_pred_sev_rounded = np.clip(np.round(y_pred_sev), 0, 3).astype(int)
    y_true_sev_int = np.round(y_true_sev).astype(int)
    
    qwk = cohen_kappa_score(y_true_sev_int, y_pred_sev_rounded, weights='quadratic')
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mae': mae,
        'qwk': qwk
    }

def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion Matrix', save_path=None):
    """Plots and optionally saves a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_training_curves(train_losses, val_losses, metric_names, train_metrics, val_metrics, save_dir='plots'):
    """Plots training and validation curves."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Plot Losses
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'loss_curve.png'))
    plt.close()
    
    # Plot Metrics
    for metric in metric_names:
        if metric in train_metrics and metric in val_metrics:
            plt.figure(figsize=(10, 5))
            plt.plot(train_metrics[metric], label=f'Train {metric}')
            plt.plot(val_metrics[metric], label=f'Validation {metric}')
            plt.title(f'Training and Validation {metric.capitalize()}')
            plt.xlabel('Epochs')
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(save_dir, f'{metric}_curve.png'))
            plt.close()
