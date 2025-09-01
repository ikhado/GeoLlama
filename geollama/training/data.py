import os
import copy
import json
import re
import numpy as np
import torch
import transformers
from transformers import MllamaProcessor, BatchFeature
from transformers.image_transforms import convert_to_rgb
from transformers.image_utils import make_nested_list_of_images
from transformers.models.mllama.processing_mllama import build_string_from_input, get_cross_attention_token_mask, \
    convert_sparse_cross_attention_mask_to_dense, MllamaProcessorKwargs
from torch.utils.data import Dataset

from PIL import Image

from geollama.constants import DEFAULT_IMAGE_TOKEN, EOT_TOKEN, START_HEADER_TOKEN, END_HEADER_TOKEN, IGNORE_INDEX
from geollama.training.params import DataArguments
import rasterio

import logging

logging.basicConfig(level=logging.INFO)


def replace_image_tokens(input_string, start_count=0):
    try:
        pattern = re.escape(DEFAULT_IMAGE_TOKEN) + r'\n?'

        matches = re.findall(pattern, input_string)
        has_image = bool(matches)
        output_string = re.sub(pattern, '', input_string)
    except Exception as e:
        print(f"error: {input_string}")

    new_count = start_count + len(matches)

    return output_string, new_count, has_image


def llava_to_openai(conversations):
    role_mapping = {"human": "user", "gpt": "assistant"}

    transformed_data = []
    image_count = 0
    for conversation in conversations:

        transformed_content, image_count, has_image = replace_image_tokens(conversation["value"], image_count)
        content = []
        if has_image:
            for _ in range(image_count):
                content.append({"type": "image"})
        content.append({"type": "text", "text": transformed_content})
        transformed_entry = {
            "role": role_mapping.get(conversation["from"], conversation["from"]),
            "content": content,
        }
        transformed_data.append(transformed_entry)

    return transformed_data


class Llama32LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str, processor: transformers.MllamaProcessor, data_args: DataArguments, padding=True):
        super(Llama32LazySupervisedDataset, self).__init__()
        list_data_dict = json.load(open(data_path, 'r'))
        self.processor = processor
        self.list_data_dict = list_data_dict
        self.data_args = data_args

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        '''
        This function is adapted from https://github.com/2U1/Llama3.2-Vision-Finetune/blob/master/src/training/data.py#L71
        '''
        sources = self.list_data_dict[i]

        images = []
        if "image" in sources:
            is_dummy = False
            image_files = sources['image']
            image_folder = self.data_args.image_folder

            if isinstance(image_files, str):
                image_files = [image_files]
            if sources['source_dataset'] == 'BigEarthNet':
                images = read_big_earth_dataset(image_folder=image_folder, dataset_name=sources['source_dataset'],
                                                record=sources)
            else:
                for image_file in image_files:
                    image_i = read_image(image_folder=image_folder, source_dataset=sources['source_dataset'],
                                         image_file=image_file)
                    images.append(image_i)
        else:
            is_dummy = True
            images = None
        sources = copy.deepcopy(llava_to_openai(sources['conversations']))

        all_input_ids = []
        all_labels = []

        for idx, j in enumerate(range(0, len(sources), 2)):
            user_input = sources[j]
            gpt_response = sources[j + 1]
            gpt_prompt = f"{gpt_response['content'][0]['text']}{EOT_TOKEN}"

            if idx == 0:
                user_prompt = self.processor.apply_chat_template([user_input], add_generation_prompt=True)
                if images is not None:
                    inputs = {}
                    images = make_nested_list_of_images(images)
                    output_kwargs = self.processor._merge_kwargs(MllamaProcessorKwargs,
                                                                 tokenizer_init_kwargs=self.processor.tokenizer.init_kwargs)
                    image_features = self.processor.image_processor(images, **output_kwargs["images_kwargs"])
                    num_tiles = image_features.pop('num_tiles')
                    inputs.update(image_features)
                    user_text = user_prompt
                    if isinstance(user_text, str):
                        user_text = [user_text]
                    user_text = [build_string_from_input(prompt=text_item, bos_token=self.processor.bos_token,
                                                         image_token=self.processor.image_token) for text_item in
                                 user_text]
                    encoding = self.processor.tokenizer(user_text, add_special_tokens=False,
                                                        return_tensors='pt')
                    inputs.update(encoding)

                    cross_attention_token_mask = [
                        get_cross_attention_token_mask(token_ids, self.processor.image_token_id) for token_ids in
                        inputs['input_ids']
                    ]

                    cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
                        cross_attention_token_mask,
                        num_tiles=num_tiles,
                        max_num_tiles=self.processor.image_processor.max_image_tiles,
                        length=max(len(input_ids) for input_ids in inputs["input_ids"]),
                    )

                    inputs["cross_attention_mask"] = cross_attention_mask
                    inputs = BatchFeature(data=inputs, tensor_type='pt')

                    pixel_values = inputs['pixel_values']
                    aspect_ratio_mask = inputs['aspect_ratio_mask']
                    aspect_ratio_ids = inputs['aspect_ratio_ids']
                    cross_attention_mask = inputs['cross_attention_mask']
                else:
                    images = [Image.new('RGB', (224, 224), (0, 0, 0))]
                    image_inputs = self.processor(images, add_special_tokens=False, return_tensors='pt')
                    pixel_values = image_inputs['pixel_values']
                    aspect_ratio_mask = image_inputs['aspect_ratio_mask']
                    aspect_ratio_ids = image_inputs['aspect_ratio_ids']
                    _, num_images, num_pixels, _, _, _ = pixel_values.shape
                    num_images = 1

                    inputs = self.processor.tokenizer(user_prompt, add_special_tokens=False, return_tensors='pt')
                    _, S = inputs['input_ids'].shape
                    cross_attention_mask = torch.zeros(1, S, num_images, num_pixels)

                    del image_inputs

                prompt_input_ids = inputs["input_ids"]
            else:
                user_prompt = f"{START_HEADER_TOKEN}{user_input['role']}{END_HEADER_TOKEN}\n\n{user_input['content'][0]['text']}{EOT_TOKEN}{START_HEADER_TOKEN}{gpt_response['role']}{END_HEADER_TOKEN}\n\n"
                prompt_input_ids = self.processor.tokenizer(user_prompt, add_special_tokens=False, return_tensors='pt')[
                    'input_ids']

            response_input_ids = self.processor.tokenizer(gpt_prompt, add_special_tokens=False, return_tensors='pt')[
                'input_ids']

            input_ids = torch.cat([prompt_input_ids, response_input_ids], dim=1).squeeze(0)
            labels = torch.cat(
                [
                    torch.tensor([IGNORE_INDEX] * len(prompt_input_ids[0])),
                    response_input_ids.squeeze(0),
                ],
                dim=0,
            )
            all_input_ids.append(input_ids)
            all_labels.append(labels)
        input_ids = torch.cat(all_input_ids, dim=0).to(torch.long)
        labels = torch.cat(all_labels, dim=0).to(torch.long)

        B, old_len, N, T = cross_attention_mask.shape
        if is_dummy:
            new_cross_attention_mask = torch.zeros((B, len(input_ids), N, T), dtype=cross_attention_mask.dtype)
            new_cross_attention_mask[:, :old_len, :, :] = cross_attention_mask
        else:
            new_cross_attention_mask = torch.ones((B, len(input_ids), N, T), dtype=cross_attention_mask.dtype)
            new_cross_attention_mask[:, :old_len, :, :] = cross_attention_mask

        attention_mask = (input_ids > -1000000).to(torch.long)

        data_dict = dict(
            input_ids=input_ids,
            pixel_values=pixel_values,
            aspect_ratio_mask=aspect_ratio_mask,
            aspect_ratio_ids=aspect_ratio_ids,
            cross_attention_mask=new_cross_attention_mask,
            attention_mask=attention_mask,
            labels=labels,
        )

        return data_dict


def pad_sequence(sequences, padding_side='right', padding_value=0):
    """
    Pad a list of sequences to the same length.
    sequences: list of tensors in [seq_len, *] shape
    """
    assert padding_side in ['right', 'left']
    max_size = sequences[0].size()
    trailing_dims = max_size[1:]
    max_len = max(len(seq) for seq in sequences)
    batch_size = len(sequences)
    output = sequences[0].new_full((batch_size, max_len) + trailing_dims, padding_value)
    for i, seq in enumerate(sequences):
        length = seq.size(0)
        if padding_side == 'right':
            output.data[i, :length] = seq
        else:
            output.data[i, -length:] = seq
    return output


def pad_cross_attention_mask(cross_attention_masks):
    shapes = [cam.shape for cam in cross_attention_masks]
    max_batch = len(cross_attention_masks)
    max_len = max(s[1] for s in shapes)
    max_num_images = max(s[2] for s in shapes)
    max_num_tiles = max(s[3] for s in shapes)

    batch_cam = torch.zeros(
        (len(cross_attention_masks), max_len, max_num_images, max_num_tiles),
        dtype=cross_attention_masks[0].dtype,
        device=cross_attention_masks[0].device
    )

    for i, cam in enumerate(cross_attention_masks):
        B, L, N, T = cam.shape
        batch_cam[i, :L, :N, :T] = cam

    return batch_cam


class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    def __init__(self, pad_token_id: int, processor: transformers.ProcessorMixin):
        self.pad_token_id = pad_token_id
        self.processor = processor

    def __call__(self, examples):
        batch_input_ids = []
        batch_label_ids = []
        batch_pixel_values = []
        batch_aspect_ratio_ids = []
        batch_aspect_ratio_mask = []
        batch_cross_attention_mask = []

        for example in examples:
            batch_input_ids.append(example["input_ids"])
            batch_pixel_values.append(example.get("pixel_values"))
            batch_aspect_ratio_ids.append(example.get("aspect_ratio_ids"))
            batch_aspect_ratio_mask.append(example.get("aspect_ratio_mask"))
            batch_cross_attention_mask.append(example.get("cross_attention_mask"))
            if "labels" in example and example["labels"] is not None:
                batch_label_ids.append(example["labels"])

        input_ids = pad_sequence(
            batch_input_ids, padding_side='right', padding_value=self.pad_token_id
        )
        if len(batch_label_ids) != 0:
            labels = pad_sequence(
                batch_label_ids, padding_side='right', padding_value=IGNORE_INDEX
            )
        else:
            labels = None

        cross_attention_mask = pad_cross_attention_mask(batch_cross_attention_mask)

        attention_mask = input_ids != self.pad_token_id
        pixel_values = torch.cat(batch_pixel_values, dim=0)
        aspect_ratio_ids = torch.cat(batch_aspect_ratio_ids, dim=0)
        aspect_ratio_mask = torch.cat(batch_aspect_ratio_mask, dim=0)

        batch_dict = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )

        batch_dict['pixel_values'] = pixel_values
        batch_dict['aspect_ratio_ids'] = aspect_ratio_ids
        batch_dict['aspect_ratio_mask'] = aspect_ratio_mask
        batch_dict['cross_attention_mask'] = cross_attention_mask

        return batch_dict


def make_supervised_data_module(processor, data_args):
    """Make dataset and collator for supervised fine-tuning."""
    sft_dataset = Llama32LazySupervisedDataset(
        data_path=data_args.data_path, processor=processor, data_args=data_args
    )
    data_collator = DataCollatorForSupervisedDataset(pad_token_id=processor.tokenizer.pad_token_id, processor=processor)

    return dict(train_dataset=sft_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def read_image(image_folder, source_dataset, image_file):
    if source_dataset is not None:
        full_image_path = os.path.join(image_folder, source_dataset, image_file)
    else:
        full_image_path = os.path.join(image_folder, image_file)
    image = Image.open(full_image_path).convert('RGB')
    return image


def read_big_earth_dataset(image_folder, record, dataset_name='BigEarthNet'):
    '''
    Reads 3-band combinations (false RGBs) from a BigEarthNet sample.
    Returns a list of 3D numpy arrays, each shaped (H, W, 3).

    band_combines:
        - ['B04', 'B03', 'B02'] : True color (RGB)
        - ['B05', 'B06', 'B07'] : Vegetation + Red-edge
        - ['B08A', 'B11', 'B12']: SWIR/vegetation stress
    '''
    band_combinations = [['B04', 'B03', 'B02'], ['B05', 'B06', 'B07'], ['B8A', 'B11', 'B12']]
    images = []

    for index, band_group in enumerate(band_combinations):

        band_paths = [
            os.path.join(image_folder, dataset_name, record['folder_path'], record['image_id'] + f"_{band}.tif")
            for band in band_group
        ]

        band_arrays = []
        for path in band_paths:
            with rasterio.open(path) as src:
                band = src.read(1)
                band_arrays.append(band)

        # Stack to shape (H, W, 3)
        image = np.stack(band_arrays, axis=-1)

        image = numpy_to_pil(image)
        image = convert_to_rgb(image)
        images.append(np.array(image))

    return images


def numpy_to_pil(image_np, clip_percentile=98):
    """
    Convert a high dynamic range NumPy image (H, W, 3) to a PIL RGB image.

    Args:
        image_np (np.ndarray): Input image with raw reflectance (float or int).
        clip_percentile (float): Percentile to clip for contrast enhancement (default: 98).

    Returns:
        PIL.Image.Image: RGB image
    """
    # Clip extreme values to avoid outliers
    clip_val = np.percentile(image_np, clip_percentile)
    image_np = np.clip(image_np, 0, clip_val)

    # Normalize to 0–1
    image_np = image_np - image_np.min()
    if image_np.max() > 0:
        image_np = image_np / image_np.max()

    # Convert to 8-bit
    image_uint8 = (image_np * 255).astype(np.uint8)
    return Image.fromarray(image_uint8)
