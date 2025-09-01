import torch
from typing import Dict, List, Optional
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm


class LLamaVEvaluator:
    def __init__(self, model, tokenizer, image_processor, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.device = device
        self.model.eval()
        self.model.to(device)

    @torch.no_grad()
    def evaluate(self, eval_dataloader: DataLoader, metrics: List[str]) -> Dict[str, float]:
        """
        Evaluate the model on the given dataloader using specified metrics.

        Args:
            eval_dataloader: DataLoader containing evaluation data
            metrics: List of metric names to compute

        Returns:
            Dictionary containing metric names and their values
        """
        results = {}
        all_preds = []
        all_labels = []

        for batch in tqdm(eval_dataloader, desc="Evaluating"):
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            # Get model outputs
            outputs = self.model(**batch)

            # Store predictions and labels
            predictions = outputs.logits.argmax(-1)
            all_preds.extend(predictions.cpu().numpy())
            if 'labels' in batch:
                all_labels.extend(batch['labels'].cpu().numpy())

        # Calculate metrics
        for metric in metrics:
            if metric == 'accuracy':
                results[metric] = np.mean(np.array(all_preds) == np.array(all_labels))
            # Add more metrics as needed

        return results

    @torch.no_grad()
    def generate_and_evaluate(self,
                              eval_dataloader: DataLoader,
                              max_new_tokens: int = 256,
                              temperature: float = 1.0,
                              top_p: float = 0.9) -> Dict[str, List[str]]:
        """
        Generate responses and evaluate them for tasks requiring text generation.

        Args:
            eval_dataloader: DataLoader containing evaluation data
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter

        Returns:
            Dictionary containing generated responses and ground truth
        """
        generations = []
        ground_truth = []

        for batch in tqdm(eval_dataloader, desc="Generating responses"):
            # Process images if present
            if 'images' in batch:
                processed_images = self.image_processor(batch['images'],
                                                        return_tensors='pt')['pixel_values'].to(self.device)
            else:
                processed_images = None

            # Generate response
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=processed_images if processed_images is not None else None,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
            )

            # Decode generated responses
            generated_texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            generations.extend(generated_texts)

            # Store ground truth if available
            if 'labels' in batch:
                truth_texts = self.tokenizer.batch_decode(batch['labels'], skip_special_tokens=True)
                ground_truth.extend(truth_texts)

        return {
            'generated_responses': generations,
            'ground_truth': ground_truth if ground_truth else None
        }

    def compute_perplexity(self, eval_dataloader: DataLoader) -> float:
        """
        Compute perplexity on the evaluation dataset.

        Args:
            eval_dataloader: DataLoader containing evaluation data

        Returns:
            Perplexity score
        """
        total_loss = 0
        total_tokens = 0

        for batch in tqdm(eval_dataloader, desc="Computing perplexity"):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            outputs = self.model(**batch)
            loss = outputs.loss

            # Sum up loss and number of tokens
            total_loss += loss.item() * batch['input_ids'].size(1)
            total_tokens += batch['input_ids'].size(1)

        # Calculate perplexity
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss))

        return perplexity.item()
