import copy

import torch
from torch.utils.data import Dataset
import transformers
from transformers import BatchFeature
from transformers.image_utils import make_nested_list_of_images
from transformers.models.mllama.processing_mllama import build_string_from_input, get_cross_attention_token_mask, \
    convert_sparse_cross_attention_mask_to_dense, MllamaProcessorKwargs

from geollama.constants import DEFAULT_IMAGE_TOKEN, EOT_TOKEN, END_HEADER_TOKEN, START_HEADER_TOKEN, IGNORE_INDEX
from geollama.eval.utils import read_bigearth_dataset, replace_llava_style_image_token, prompt_text
import json
from PIL import Image

from geollama.training.data import llava_to_openai, read_big_earth_dataset, read_image

prompt_text = (
    "Describe the details of this remote sensing image"
)


class TestGeollamaDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str, processor: transformers.MllamaProcessor, image_folder: str):
        super(TestGeollamaDataset, self).__init__()
        list_data_dict = json.load(open(data_path, 'r'))
        self.processor = processor
        self.list_data_dict = list_data_dict
        self.image_folder = image_folder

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
            image_folder = self.image_folder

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

        for idx, j in enumerate(range(0, len(sources), 2)):
            user_input = sources[j]

            # gpt_response = sources[j + 1]
            # gpt_prompt = f"{gpt_response['content'][0]['text']}{EOT_TOKEN}"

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


            input_ids = prompt_input_ids.squeeze(0)

            all_input_ids.append(input_ids)
        input_ids = torch.cat(all_input_ids, dim=0).to(torch.long)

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
            labels=None,
        )

        return data_dict
    # def __getitem__(self, i):
    #
    #     source = self.list_data_dict[i]
    #
    #     is_dummy = False
    #     images, user_input = read_bigearth_dataset(image_folder=self.image_folder, record=source)
    #     images = make_nested_list_of_images(images)
    #     inputs = {}
    #
    #     output_kwargs = self.processor._merge_kwargs(MllamaProcessorKwargs,
    #                                                  tokenizer_init_kwargs=self.processor.tokenizer.init_kwargs)
    #     image_features = self.processor.image_processor(images, **output_kwargs["images_kwargs"])
    #
    #     num_tiles = image_features.pop('num_tiles')
    #     inputs.update(image_features)
    #
    #     temp_text = prompt_text
    #
    #     question = (DEFAULT_IMAGE_TOKEN + "\n") * 1 + temp_text
    #     user_text = replace_llava_style_image_token(question, new_image_token=self.processor.image_token)
    #
    #     if isinstance(user_text, str):
    #         user_text = [user_text]
    #
    #     user_text = [build_string_from_input(prompt=text_item, bos_token=self.processor.bos_token,
    #                                          image_token=self.processor.image_token) for text_item in
    #                  user_text]
    #     encoding = self.processor.tokenizer(user_text, add_special_tokens=False,
    #                                         return_tensors='pt')
    #
    #     inputs.update(encoding)
    #
    #     cross_attention_token_mask = [
    #         get_cross_attention_token_mask(token_ids, self.processor.image_token_id) for token_ids in
    #         inputs['input_ids']
    #     ]
    #
    #     cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
    #         cross_attention_token_mask,
    #         num_tiles=num_tiles,
    #         max_num_tiles=self.processor.image_processor.max_image_tiles,
    #         length=max(len(input_ids) for input_ids in inputs["input_ids"]),
    #     )
    #
    #     inputs["cross_attention_mask"] = cross_attention_mask
    #     input_ids = inputs['input_ids']
    #     input_ids = input_ids.squeeze(0)
    #
    #     input_ids = torch.cat([input_ids], dim=0).to(torch.long)
    #     inputs = BatchFeature(data=inputs, tensor_type='pt')
    #
    #     pixel_values = inputs['pixel_values']
    #     aspect_ratio_mask = inputs['aspect_ratio_mask']
    #     aspect_ratio_ids = inputs['aspect_ratio_ids']
    #     cross_attention_mask = inputs['cross_attention_mask']
    #
    #     B, old_len, N, T = cross_attention_mask.shape
    #     if is_dummy:
    #         new_cross_attention_mask = torch.zeros((B, len(input_ids), N, T),
    #                                                dtype=cross_attention_mask.dtype)
    #         new_cross_attention_mask[:, :old_len, :, :] = cross_attention_mask
    #     else:
    #         new_cross_attention_mask = torch.ones((B, len(input_ids), N, T), dtype=cross_attention_mask.dtype)
    #         new_cross_attention_mask[:, :old_len, :, :] = cross_attention_mask
    #
    #     attention_mask = (input_ids > -1000000).to(torch.long)
    #
    #     data_dict = dict(
    #         input_ids=input_ids,
    #         pixel_values=pixel_values,
    #         aspect_ratio_mask=aspect_ratio_mask,
    #         aspect_ratio_ids=aspect_ratio_ids,
    #         cross_attention_mask=new_cross_attention_mask,
    #         attention_mask=attention_mask,
    #     )
    #
    #     return data_dict
