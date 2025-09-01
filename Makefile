NUM_GPUS=2
MODEL_NAME=lmsys/vicuna-13b-v1.5
DATA_PATH=/mnt/storage/llms/llava/chat.json
IMAGE_FOLDER=/mnt/storage/llms/llava/images
OUTPUT_DIR=./checkpoints/llava-v1.5-13b-pretrain
DEEPSPEED_CONFIG=./scripts/zero2.json
TRAIN_SCRIPT=llava/train/train_mem.py
VISION_TOWER=openai/clip-vit-large-patch14-336

TRAIN_ARGS=\
	--deepspeed $(DEEPSPEED_CONFIG) \
	--model_name_or_path $(MODEL_NAME) \
	--version plain \
	--data_path $(DATA_PATH) \
	--image_folder $(IMAGE_FOLDER) \
	--vision_tower $(VISION_TOWER) \
	--mm_projector_type mlp2x_gelu \
	--tune_mm_mlp_adapter True \
	--mm_vision_select_layer -2 \
	--mm_use_im_start_end False \
	--mm_use_im_patch_token False \
	--bf16 True \
	--output_dir $(OUTPUT_DIR) \
	--num_train_epochs 1 \
	--per_device_train_batch_size 8 \
	--per_device_eval_batch_size 8 \
	--gradient_accumulation_steps 1 \
	--evaluation_strategy "no" \
	--save_strategy "steps" \
	--save_steps 24000 \
	--save_total_limit 1 \
	--learning_rate 1e-3 \
	--weight_decay 0. \
	--warmup_ratio 0.03 \
	--lr_scheduler_type "cosine" \
	--logging_steps 5 \
	--tf32 True \
	--model_max_length 2048 \
	--gradient_checkpointing True \
	--dataloader_num_workers 4 \
	--lazy_preprocess True \
	--report_to none

.PHONY: run

run:
	deepspeed --num_gpus=$(NUM_GPUS) $(TRAIN_SCRIPT) $(TRAIN_ARGS)
