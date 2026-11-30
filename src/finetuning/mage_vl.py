"""Supervised decoder-LoRA tuning for the cached Mage-VL checkpoint (Python API).

Each JSONL line is one independent example, e.g.:
    {"clip_id":"visit1", "frames":["roi/001.png","roi/002.png"],
     "prompt":"Describe visible hand actions.", "answer":"The hands are obscured."}

Use ordered, clean ROI images, not stamped frames. Paths are relative to the
manifest. Make train/validation manifests by visit before producing windows.

    from finetuning.mage_vl import train_lora
    losses = train_lora('train.jsonl', 'adapters/mage-bay', gpu=0)
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image, ImageOps
from tqdm import tqdm

from huggingface_inferences.mage_vl import DEFAULT_MODEL, MageVL


@dataclass(frozen=True)
class Example:
    frames: tuple[Path, ...]
    prompt: str
    answer: str


def load_examples(manifest: str | Path) -> list[Example]:
    path = Path(manifest)
    examples = []
    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                frames, prompt, answer = (row[k] for k in ('frames', 'prompt', 'answer'))
                if not isinstance(frames, list) or not frames or not all(isinstance(p, str) and p for p in frames):
                    raise ValueError('frames must be a nonempty ordered list of image paths')
                if not all(isinstance(s, str) and s.strip() for s in (prompt, answer)):
                    raise ValueError('prompt and answer must be nonempty strings')
                files = tuple(path.parent / p for p in frames)
                for file in files:
                    if not file.is_file():
                        raise ValueError(f'frame not found: {file}')
                examples.append(Example(files, prompt.strip(), answer.strip()))
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f'{path}:{line_no}: {exc}') from exc
    if not examples:
        raise ValueError(f'Empty manifest: {path}')
    return examples


def training_inputs(processor, example: Example):
    """One unpadded window. Only answer tokens and the end-of-turn token get loss."""
    frames = []
    for path in example.frames:
        with Image.open(path) as image:
            rgb = image.convert('RGB')
        if frames and rgb.size != frames[0].size:
            rgb = ImageOps.pad(rgb, frames[0].size)
        frames.append(rgb)
    messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': example.prompt}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prefix], videos=[frames], return_tensors='pt')
    # Measure the *expanded* prefix; the processor replaces the video placeholder
    # with a variable number of visual tokens. Raw prompt length is not sufficient.
    ids = batch['input_ids']
    tokenizer = processor.tokenizer
    answer = tokenizer.encode(example.answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    target = ids.new_tensor([answer])
    batch['input_ids'] = torch.cat((ids, target), dim=1)
    mask = batch['attention_mask']
    batch['attention_mask'] = torch.cat((mask, mask.new_ones(target.shape)), dim=1)
    batch['labels'] = torch.cat((torch.full_like(ids, -100), target), dim=1)
    return batch


def train_lora(manifest: str | Path, output_dir: str | Path, *, model: str | Path = DEFAULT_MODEL,
               gpu: int = 0, epochs: int = 1, lr: float = 1e-4, rank: int = 8,
               alpha: int = 16, grad_accum: int = 1, seed: int = 42) -> list[float]:
    """Train one window per forward pass, save a PEFT adapter, return mean loss per epoch."""
    if min(epochs, rank, alpha, grad_accum) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('epochs, rank, alpha, grad_accum and lr must be positive')
    if not 0 <= gpu < torch.cuda.device_count():
        raise ValueError(f'CUDA device {gpu} is unavailable')
    examples = load_examples(manifest)
    torch.manual_seed(seed)
    mage = MageVL(model, gpus=(gpu,))
    base = mage.model
    adapter = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha, bias='none',
        target_modules=r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)',
    ))
    adapter.train()
    base.visual.eval()
    base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    order_rng = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        order = torch.randperm(len(examples), generator=order_rng).tolist()
        total_loss = 0.
        for step, index in enumerate(tqdm(order, desc=f'Mage LoRA epoch {epoch + 1}/{epochs}')):
            batch = training_inputs(mage.processor, examples[index]).to(base.device)
            batch['pixel_values'] = batch['pixel_values'].to(base.dtype)
            loss = adapter(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite training loss at example {index}')
            group_size = min(grad_accum, len(order) - (step // grad_accum) * grad_accum)
            (loss / group_size).backward()
            total_loss += loss.detach().item()
            if (step + 1) % grad_accum == 0 or step + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        history.append(total_loss / len(order))
    adapter.save_pretrained(output_dir, save_embedding_layers=False)
    return history
