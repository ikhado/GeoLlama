import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
from peft import PeftModel
from typing import Optional, Tuple, Dict
import logging

from geollama.model.llama32_arch import GeoLlama32Model

logger = logging.getLogger(__name__)


class ModelLoader:
    def __init__(self,
                 model_path: str,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 load_8bit: bool = False,
                 load_4bit: bool = False,
                 lora_weights: Optional[str] = None):
        """
        Initialize the model loader.

        Args:
            model_path: Path to the pre-trained model
            device: Device to load the model on ('cuda' or 'cpu')
            load_8bit: Whether to load the model in 8-bit precision
            load_4bit: Whether to load the model in 4-bit precision
            lora_weights: Path to LoRA weights if using LoRA
        """
        self.model_path = model_path
        self.device = device
        self.load_8bit = load_8bit
        self.load_4bit = load_4bit
        self.lora_weights = lora_weights

    def load_model_and_tokenizer(self) -> Tuple[AutoModelForCausalLM, AutoTokenizer, AutoProcessor]:
        """
        Load the pre-trained model, tokenizer, and image processor.

        Returns:
            Tuple of (model, tokenizer, image_processor)
        """
        logger.info(f"Loading model from {self.model_path}")

        processor = AutoProcessor.from_pretrained(model_args.model_id)

        # use unk rather than eos token to prevent endless generation
        processor.tokenizer.padding_side = 'right'

        # Prepare model loading kwargs
        model_kwargs = {
            "torch_dtype": torch.float16,
            "trust_remote_code": True
        }

        if self.load_8bit:
            model_kwargs["load_in_8bit"] = True
        elif self.load_4bit:
            model_kwargs["load_in_4bit"] = True
            model_kwargs["quantization_config"] = {
                "bnb_4bit_compute_dtype": torch.float16,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True
            }

        model = GeoLlama32Model.from_pretrained(
            self.model_path,
            **model_kwargs
        )

        # Load LoRA weights if specified
        if self.lora_weights is not None:
            logger.info(f"Loading LoRA weights from {self.lora_weights}")
            model = PeftModel.from_pretrained(
                model,
                self.lora_weights,
                torch_dtype=torch.float16
            )

        # Move model to device if not using 8-bit or 4-bit quantization
        if not (self.load_8bit or self.load_4bit):
            model.to(self.device)

        # Set model to evaluation mode
        model.eval()

        return model, tokenizer, image_processor

    def load_model_with_safeguards(self) -> Dict:
        """
        Load the model with error handling and memory management.

        Returns:
            Dictionary containing model, tokenizer, image_processor, and device
        """
        try:
            # Clear CUDA cache before loading
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Load model components
            model, tokenizer, image_processor = self.load_model_and_tokenizer()

            # Basic model verification
            if hasattr(model, 'config'):
                logger.info(f"Model configuration: {model.config}")

            # Check if model is on correct device
            if not (self.load_8bit or self.load_4bit):
                assert next(model.parameters()).device.type == self.device, \
                    f"Model not on correct device. Expected {self.device}, got {next(model.parameters()).device.type}"

            return {
                "model": model,
                "tokenizer": tokenizer,
                "image_processor": image_processor,
                "device": self.device
            }

        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise


def load_pretrained_model(
    model_path: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    load_8bit: bool = False,
    load_4bit: bool = False,
    lora_weights: Optional[str] = None
) -> Dict:
    """
    Convenience function to load a pre-trained model.

    Args:
        model_path: Path to the pre-trained model
        device: Device to load the model on
        load_8bit: Whether to load in 8-bit precision
        load_4bit: Whether to load in 4-bit precision
        lora_weights: Path to LoRA weights if using LoRA

    Returns:
        Dictionary containing model, tokenizer, image_processor, and device
    """
    loader = ModelLoader(
        model_path=model_path,
        device=device,
        load_8bit=load_8bit,
        load_4bit=load_4bit,
        lora_weights=lora_weights
    )
    return loader.load_model_with_safeguards()
