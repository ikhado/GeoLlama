# evaluation.py
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, BatchFeature

from geollama.constants import DEFAULT_IMAGE_TOKEN
from geollama.eval.test_data_loader import TestGeollamaDataset
from geollama.eval.utils import read_conversation, make_batch, get_pixel_features
from geollama.model.llama32_arch import GeoLlama32Model
from geollama.training.data import make_supervised_data_module, DataCollatorForSupervisedDataset


def load_model(checkpoint_path, model_id, device="cuda"):
    """
    Load the sharded safetensors model with its checkpoint
    """
    # Load processor
    processor = AutoProcessor.from_pretrained(model_id)

    # Set compute dtype (adjust based on your needs)
    compute_dtype = torch.float16

    # Load the sharded model weights
    # The model will be automatically loaded from all shards
    model = GeoLlama32Model.from_pretrained(
        checkpoint_path,
        torch_dtype=compute_dtype,
        device_map={"": device},
    )

    # use unk rather than eos token to prevent endless generation
    processor.tokenizer.padding_side = 'right'

    model.config.tokenizer_model_max_length = processor.tokenizer.model_max_length
    model.config.tokenizer_padding_side = processor.tokenizer.padding_side

    # Set model configuration
    model.config.text_config.use_cache = True

    model.eval()
    return model, processor


def evaluate_single_example(model, processor):
    """
    Evaluate model on a single example
    """
    test_image = '4358_2815_patch11.png'
    conversations = [
        {
            "from": "human",
            "value": (DEFAULT_IMAGE_TOKEN + "\n") + "Where are the largest areas of tree cover located??"
            # use one of the instructions above
        },
        {
            "from": "gpt",
            "value": ""
            # use one of the instructions above
        }
    ]

    test_images = [os.path.join(folder_i, test_image) for folder_i in [
        "s2_rgb_images",
        "s2_band_5_6_7_images",
        "s2_band_8_11_12_images"
    ]]

    test_conversation = {
        "image": test_images,
        "source_dataset": 'ChatEarthNet',
        "conversations": conversations,
    }

    data_folder = '/home/jovyan/workspace/dataset/GeoLlama'

    inputs = read_conversation(processor=processor, sources=test_conversation, image_folder=data_folder)
    inputs = BatchFeature(data=inputs, tensor_type='pt').to(model.device)

    inputs = make_batch([inputs], processor)

    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    response = processor.decode(outputs[0], skip_special_tokens=True)
    return response


def evaluate_batch(model, processor, test_dataloader):
    """
    Evaluate model on a batch of examples
    """
    results = []
    for item in tqdm(test_dataloader):
        with torch.no_grad():
            item = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in item.items()}
            outputs = model.generate(
                **item,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
            predict = processor.batch_decode(outputs, skip_special_tokens=True)
            print(predict)
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate GeoLlama model')
    parser.add_argument('--checkpoint-path', type=str,
                        help='Path to the checkpoint directory containing the model files',
                        default='/home/jovyan/workspace/pretrained/GeoLlama/250510_1521/checkpoint-4945')
    parser.add_argument('--model-id', type=str,
                        help='Base model ID or path', default='meta-llama/Llama-3.2-11B-Vision-Instruct')
    parser.add_argument('--test-data-file', type=str, required=False,
                        help='Path to JSON file containing test data',
                        default='/home/jovyan/workspace/dataset/GeoLlama/BigEarthNet/bigearth_test.json')
    parser.add_argument('--output-file', type=str, default='evaluation_results.json',
                        help='Path to save evaluation results')
    parser.add_argument('--image-folder', type=str,
                        help='Path to the image folder', default='/home/jovyan/workspace/dataset/GeoLlama')

    args = parser.parse_args()

    # Load test data
    import json
    with open(args.test_data_file, 'r') as f:
        test_data = json.load(f)

    # Load model and processor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(args.checkpoint_path, args.model_id, device)

    evaluate_single_example(model, processor)

if __name__ == "__main__":
    main()
