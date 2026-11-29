#!/usr/bin/env bash
# Train the pixel-art LoRA with the official Hugging Face Diffusers example script
#
#   RANK=16 STEPS=1200 bash scripts/train_lora.sh
#   RANK=4  STEPS=1200 bash scripts/train_lora.sh      (optional)

set -euo pipefail
pip uninstall -y -q torchao 2>/dev/null || true   # Colab's old torchao breaks newer PEFT

RANK="${RANK:-16}"
STEPS="${STEPS:-1200}"
LR="${LR:-1e-4}"
BATCH="${BATCH:-1}"
GRAD_ACC="${GRAD_ACC:-4}"
DATA_DIR="${DATA_DIR:-data/processed/train}"
OUT_DIR="${OUT_DIR:-outputs/lora_r${RANK}}"
MODEL="${MODEL:-stable-diffusion-v1-5/stable-diffusion-v1-5}"
DIFFUSERS_TAG="${DIFFUSERS_TAG:-v0.32.2}"   # must match the diffusers version in requirements.txt

SCRIPT="third_party/train_text_to_image_lora.py"
if [ ! -f "$SCRIPT" ]; then
  mkdir -p third_party
  curl -fsSL "https://raw.githubusercontent.com/huggingface/diffusers/${DIFFUSERS_TAG}/examples/text_to_image/train_text_to_image_lora.py" -o "$SCRIPT"
fi

test -f "$DATA_DIR/metadata.jsonl" || { echo "missing $DATA_DIR/metadata.jsonl - run scripts/caption_blip.py --from-review"; exit 1; }

accelerate launch --mixed_precision=fp16 "$SCRIPT" \
  --pretrained_model_name_or_path="$MODEL" \
  --train_data_dir="$DATA_DIR" \
  --caption_column="text" \
  --resolution=512 \
  --random_flip \
  --train_batch_size="$BATCH" \
  --gradient_accumulation_steps="$GRAD_ACC" \
  --gradient_checkpointing \
  --max_train_steps="$STEPS" \
  --learning_rate="$LR" \
  --lr_scheduler="cosine" \
  --lr_warmup_steps=0 \
  --rank="$RANK" \
  --mixed_precision="fp16" \
  --checkpointing_steps=400 \
  --resume_from_checkpoint="latest" \
  --report_to="tensorboard" \
  --seed=42 \
  --output_dir="$OUT_DIR"

echo "LoRA saved to $OUT_DIR"
