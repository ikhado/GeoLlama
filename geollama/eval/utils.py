import os
import re

from transformers import BatchFeature

from geollama.constants import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX, EOT_TOKEN, START_HEADER_TOKEN, END_HEADER_TOKEN
from geollama.training.data import read_image, read_big_earth_dataset, llava_to_openai, pad_sequence, \
    pad_cross_attention_mask
from transformers.image_utils import make_nested_list_of_images
from transformers.models.mllama.processing_mllama import build_string_from_input, get_cross_attention_token_mask, \
    convert_sparse_cross_attention_mask_to_dense, MllamaProcessorKwargs
import torch
from PIL import Image
import copy

BigEarth_LABELS = [
    'Urban fabric',
    'Industrial or commercial units',
    'Arable land',
    'Permanent crops',
    'Pastures',
    'Complex cultivation patterns',
    'Land principally occupied by agriculture, with significant areas of natural vegetation',
    'Agro-forestry areas',
    'Broad-leaved forest',
    'Coniferous forest',
    'Mixed forest',
    'Natural grassland and sparsely vegetated areas',
    'Moors, heathland and sclerophyllous vegetation',
    'Transitional woodland/shrub',
    'Beaches, dunes, sands',
    'Inland wetlands',
    'Coastal wetlands',
    'Inland waters',
    'Marine waters'
]

question = "Classify this remote sensing image into one or more of the following classes:"
# Join with semicolons instead of commas
label_string = "\n ".join(BigEarth_LABELS)

prompt_text = (
    f"Classify this remote sensing image into one or more of the following classes: {label_string}. "
    "\nAnswer using one word or a short phrase for each class, separated by semicolons. Answer with class names only, no explanation or sentence."
)


def read_bigearth_dataset(image_folder, record, source_dataset='BigEarthNet'):
    """
    record example:
    record = {
        "question_id": str(row["patch_id"]),
        "image_id": row['patch_id'],
        "folder_path": os.path.join('BigEarthNet-S2', folder_name),
        "text": prompt_text,
        "ground_truth": ground_truth
    }
    """
    images = []
    band_combinations = [['B04', 'B03', 'B02'], ['B05', 'B06', 'B07'], ['B8A', 'B11', 'B12']]
    updated_image_folder = os.path.join(image_folder, source_dataset, record['folder_path'], record['image'])
    for index, band_group in enumerate(band_combinations):
        filename = f"{record['image']}_{'_'.join(band_group)}.png"
        image_i = read_image(image_folder=updated_image_folder, source_dataset=None,
                             image_file=filename)
        images.append(image_i)
    return images


def replace_llava_style_image_token(text, new_image_token):
    pattern = re.escape(DEFAULT_IMAGE_TOKEN) + r'\n?'
    output_string = re.sub(pattern, new_image_token, text)
    return output_string


def get_pixel_features(processor, sources, image_folder):
    images = []
    if "image" in sources:
        is_dummy = False
        image_files = sources['image']
        image_folder = image_folder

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
        images = None

    inputs = {}

    images = make_nested_list_of_images(images)
    output_kwargs = processor._merge_kwargs(MllamaProcessorKwargs,
                                            tokenizer_init_kwargs=processor.tokenizer.init_kwargs)
    image_features = processor.image_processor(images, **output_kwargs["images_kwargs"])
    num_tiles = image_features.pop('num_tiles')
    inputs.update(image_features)

    cross_attention_token_mask = [
        get_cross_attention_token_mask(token_ids, processor.image_token_id) for token_ids in
        inputs['input_ids']
    ]

    cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
        cross_attention_token_mask,
        num_tiles=num_tiles,
        max_num_tiles=processor.image_processor.max_image_tiles,
        length=max(len(input_ids) for input_ids in inputs["input_ids"]),
    )

    inputs["cross_attention_mask"] = cross_attention_mask
    inputs = BatchFeature(data=inputs, tensor_type='pt')
    return inputs, images


def read_conversation(processor, sources, image_folder):
    images = []
    if "image" in sources:
        is_dummy = False
        image_files = sources['image']
        image_folder = image_folder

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

    if len(sources) == 1:
        user_input = sources[0]
        user_prompt = processor.apply_chat_template([user_input], add_generation_prompt=True)
        inputs = {}
        images = make_nested_list_of_images(images)
        output_kwargs = processor._merge_kwargs(MllamaProcessorKwargs,
                                                tokenizer_init_kwargs=processor.tokenizer.init_kwargs)
        image_features = processor.image_processor(images, **output_kwargs["images_kwargs"])
        num_tiles = image_features.pop('num_tiles')
        inputs.update(image_features)
        user_text = user_prompt
        if isinstance(user_text, str):
            user_text = [user_text]
        user_text = [build_string_from_input(prompt=text_item, bos_token=processor.bos_token,
                                             image_token=processor.image_token) for text_item in
                     user_text]
        encoding = processor.tokenizer(user_text, add_special_tokens=False,
                                       return_tensors='pt')
        inputs.update(encoding)

        cross_attention_token_mask = [
            get_cross_attention_token_mask(token_ids, processor.image_token_id) for token_ids in
            inputs['input_ids']
        ]

        cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
            cross_attention_token_mask,
            num_tiles=num_tiles,
            max_num_tiles=processor.image_processor.max_image_tiles,
            length=max(len(input_ids) for input_ids in inputs["input_ids"]),
        )

        inputs["cross_attention_mask"] = cross_attention_mask

        inputs = BatchFeature(data=inputs, tensor_type='pt')

        pixel_values = inputs['pixel_values']
        aspect_ratio_mask = inputs['aspect_ratio_mask']
        aspect_ratio_ids = inputs['aspect_ratio_ids']
        cross_attention_mask = inputs['cross_attention_mask']

        input_ids = inputs['input_ids']
        input_ids = input_ids.squeeze(0)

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
        )

        return data_dict

    for idx, j in enumerate(range(0, len(sources), 2)):
        user_input = sources[j]
        gpt_response = sources[j + 1]
        gpt_prompt = f"{gpt_response['content'][0]['text']}{EOT_TOKEN}"

        if idx == 0:
            user_prompt = processor.apply_chat_template([user_input], add_generation_prompt=True)
            if images is not None:
                inputs = {}
                images = make_nested_list_of_images(images)
                output_kwargs = processor._merge_kwargs(MllamaProcessorKwargs,
                                                        tokenizer_init_kwargs=processor.tokenizer.init_kwargs)
                image_features = processor.image_processor(images, **output_kwargs["images_kwargs"])
                num_tiles = image_features.pop('num_tiles')
                inputs.update(image_features)
                user_text = user_prompt
                if isinstance(user_text, str):
                    user_text = [user_text]
                user_text = [build_string_from_input(prompt=text_item, bos_token=processor.bos_token,
                                                     image_token=processor.image_token) for text_item in
                             user_text]
                encoding = processor.tokenizer(user_text, add_special_tokens=False,
                                               return_tensors='pt')
                inputs.update(encoding)

                cross_attention_token_mask = [
                    get_cross_attention_token_mask(token_ids, processor.image_token_id) for token_ids in
                    inputs['input_ids']
                ]

                cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
                    cross_attention_token_mask,
                    num_tiles=num_tiles,
                    max_num_tiles=processor.image_processor.max_image_tiles,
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
                image_inputs = processor(images, add_special_tokens=False, return_tensors='pt')
                pixel_values = image_inputs['pixel_values']
                aspect_ratio_mask = image_inputs['aspect_ratio_mask']
                aspect_ratio_ids = image_inputs['aspect_ratio_ids']
                _, num_images, num_pixels, _, _, _ = pixel_values.shape
                num_images = 1

                inputs = processor.tokenizer(user_prompt, add_special_tokens=False, return_tensors='pt')
                _, S = inputs['input_ids'].shape
                cross_attention_mask = torch.zeros(1, S, num_images, num_pixels)

                del image_inputs

            prompt_input_ids = inputs["input_ids"]
        else:
            user_prompt = f"{START_HEADER_TOKEN}{user_input['role']}{END_HEADER_TOKEN}\n\n{user_input['content'][0]['text']}{EOT_TOKEN}{START_HEADER_TOKEN}{gpt_response['role']}{END_HEADER_TOKEN}\n\n"
            prompt_input_ids = processor.tokenizer(user_prompt, add_special_tokens=False, return_tensors='pt')[
                'input_ids']

        response_input_ids = processor.tokenizer(gpt_prompt, add_special_tokens=False, return_tensors='pt')[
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


def make_batch(examples, processor):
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
        batch_input_ids, padding_side='right', padding_value=processor.tokenizer.pad_token_id
    )
    if len(batch_label_ids) != 0:
        labels = pad_sequence(
            batch_label_ids, padding_side='right', padding_value=IGNORE_INDEX
        )
    else:
        labels = None

    cross_attention_mask = pad_cross_attention_mask(batch_cross_attention_mask)

    attention_mask = input_ids != processor.tokenizer.pad_token_id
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
