# -*- coding: utf-8 -*-
"""
Model Evaluation Script for Redline IndicBERT
Generates accuracy, F1, confusion matrix, and per-class metrics
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
import json


class ModelEvaluator:
    def __init__(self, model_path, test_data_path):
        self.model_path = model_path
        self.test_data_path = test_data_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load model
        print("Loading model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        self.id2label = self.model.config.id2label
        self.label2id = self.model.config.label2id
        
        print(f"Model loaded. Labels: {list(self.id2label.values())}")
    
    def load_test_data(self):
        """Load test dataset"""
        print(f"\nLoading test data from {self.test_data_path}")
        
        # Adjust based on your actual test data format
        df = pd.read_csv(self.test_data_path)
        
        # Ensure required columns exist
        if 'text' not in df.columns or 'label_id' not in df.columns:
            raise ValueError("Test data must have 'text' and 'label_id' columns")
        
        print(f"Loaded {len(df)} test samples")
        return df
    
    def predict_batch(self, texts, batch_size=32):
        """Predict labels for a batch of texts"""
        predictions = []
        confidences = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=128
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                pred_classes = torch.argmax(probs, dim=-1)
                max_probs = torch.max(probs, dim=-1)[0]
            
            predictions.extend(pred_classes.cpu().numpy())
            confidences.extend(max_probs.cpu().numpy())
        
        return np.array(predictions), np.array(confidences)
    
    def evaluate(self):
        """Run full evaluation"""
        # Load test data
        test_df = self.load_test_data()
        
        # Get predictions
        print("\nGenerating predictions...")
        y_true = test_df['label_id'].values
        texts = test_df['text'].tolist()
        
        y_pred, confidences = self.predict_batch(texts)
        
        # Calculate metrics
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        # Overall accuracy
        accuracy = accuracy_score(y_true, y_pred)
        print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Precision, Recall, F1
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        print(f"Weighted Precision: {precision:.4f}")
        print(f"Weighted Recall: {recall:.4f}")
        print(f"Weighted F1-Score: {f1:.4f}")
        
        # Macro F1
        _, _, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        print(f"Macro F1-Score: {macro_f1:.4f}")
        
        # Per-class metrics
        print("\n" + "="*60)
        print("PER-CLASS METRICS")
        print("="*60)
        
        report = classification_report(
            y_true, y_pred,
            target_names=[self.id2label[i] for i in sorted(self.id2label.keys())],
            digits=4,
            zero_division=0
        )
        print(report)
        
        # Confusion matrix
        print("\n" + "="*60)
        print("CONFUSION MATRIX")
        print("="*60)
        
        cm = confusion_matrix(y_true, y_pred)
        print(cm)
        
        # Confidence analysis
        print("\n" + "="*60)
        print("CONFIDENCE ANALYSIS")
        print("="*60)
        
        print(f"Mean Confidence: {np.mean(confidences):.4f}")
        print(f"Median Confidence: {np.median(confidences):.4f}")
        print(f"Std Confidence: {np.std(confidences):.4f}")
        
        # Confidence by correctness
        correct_mask = (y_true == y_pred)
        print(f"\nMean Confidence (Correct): {np.mean(confidences[correct_mask]):.4f}")
        print(f"Mean Confidence (Incorrect): {np.mean(confidences[~correct_mask]):.4f}")
        
        # Save results
        results = {
            'accuracy': float(accuracy),
            'weighted_precision': float(precision),
            'weighted_recall': float(recall),
            'weighted_f1': float(f1),
            'macro_f1': float(macro_f1),
            'mean_confidence': float(np.mean(confidences)),
            'classification_report': report
        }
        
        # Plot confusion matrix
        self.plot_confusion_matrix(cm, list(self.id2label.values()))
        
        # Plot confidence distribution
        self.plot_confidence_distribution(confidences, correct_mask)
        
        return results, cm, confidences
    
    def plot_confusion_matrix(self, cm, labels):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels,
            yticklabels=labels
        )
        plt.title('Confusion Matrix - Redline IndicBERT')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("\n✅ Confusion matrix saved: confusion_matrix.png")
        plt.close()
    
    def plot_confidence_distribution(self, confidences, correct_mask):
        """Plot confidence distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Overall distribution
        axes[0].hist(confidences, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(np.mean(confidences), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(confidences):.3f}')
        axes[0].set_xlabel('Confidence Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Overall Confidence Distribution')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Correct vs Incorrect
        axes[1].hist(confidences[correct_mask], bins=30, alpha=0.6, 
                    label=f'Correct (μ={np.mean(confidences[correct_mask]):.3f})',
                    color='green', edgecolor='black')
        axes[1].hist(confidences[~correct_mask], bins=30, alpha=0.6,
                    label=f'Incorrect (μ={np.mean(confidences[~correct_mask]):.3f})',
                    color='red', edgecolor='black')
        axes[1].set_xlabel('Confidence Score')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Confidence: Correct vs Incorrect Predictions')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('confidence_distribution.png', dpi=300, bbox_inches='tight')
        print("✅ Confidence distribution saved: confidence_distribution.png")
        plt.close()


def main():
    # CONFIGURE THESE PATHS
    MODEL_PATH = "C:/Users/somas/PycharmProjects/Redline/model/fine_tuned_indicbert"
    TEST_DATA_PATH = "C:/Users/somas/PycharmProjects/Redline/data/test_data.csv"
    
    print("="*60)
    print("REDLINE INDICBERT - MODEL EVALUATION")
    print("="*60)
    
    evaluator = ModelEvaluator(MODEL_PATH, TEST_DATA_PATH)
    results, cm, confidences = evaluator.evaluate()
    
    # Save results to JSON
    output_file = "evaluation_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to {output_file}")
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
