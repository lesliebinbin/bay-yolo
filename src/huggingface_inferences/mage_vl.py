"""Local Mage-VL image/video Q&A using Transformers.

Keep one MageVL instance per process. For clean OpenCV ROI crops use
``runner.ask_frames(question, [Image.fromarray(crop[..., ::-1]) for crop in crops])``.
Frames are in chronological order; the processor uses ordinal timestamps for
predecoded frames. Use ask_video for timestamps from an actual video file.
"""

import os
import re
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps

DEFAULT_MODEL = 'microsoft/Mage-VL'


def parse_gpu_ids(value: str) -> tuple[int, ...]:
    value = value.strip()
    if not re.fullmatch(r'[0-9]+(?:(?:\s*,\s*|\s+)[0-9]+)*', value):
        raise ValueError('Enter nonnegative GPU indices, e.g. 0 or 0,1.')
    ids = tuple(map(int, re.findall(r'[0-9]+', value)))
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate GPU indices are not allowed.')
    return ids


class MageVL:
    def __init__(self, model: str | Path = DEFAULT_MODEL, *, gpus: tuple[int, ...] | None = None):
        # Set the Hub endpoint before importing the Hub/Transformers libraries.
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoModelForCausalLM
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        path = Path(model).expanduser()
        if not path.is_dir():
            path = Path(hf_hub_download(str(model), 'config.json', local_files_only=True)).parent
        opts = dict(trust_remote_code=True, local_files_only=True)
        config = AutoConfig.from_pretrained(path, **opts)
        # Mage's processor drops trust_remote_code before loading its tokenizer.
        # Pass the resolved config directly so the tokenizer need not rediscover it.
        processor_cls = get_class_from_dynamic_module('processing_mage_vl.MageVLProcessor', str(path), local_files_only=True)
        self.processor = processor_cls.from_pretrained(path, config=config, local_files_only=True)
        placement = {'device_map': 'auto'}
        if gpus:
            if len(gpus) == 1:
                placement = {'device_map': {'': f'cuda:{gpus[0]}'}}
            else:
                import torch
                placement = {'device_map': 'balanced', 'max_memory': {i: torch.cuda.mem_get_info(i)[0] for i in gpus}}
        self.model = AutoModelForCausalLM.from_pretrained(path, config=config, dtype='auto', **placement, **opts).eval()

    def _answer(self, question, kind, media, max_new_tokens):
        import torch

        if not question.strip() or max_new_tokens < 1:
            raise ValueError('Provide a nonempty question and a positive max_new_tokens.')
        messages = [{'role': 'user', 'content': [{'type': kind}, {'type': 'text', 'text': question}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], return_tensors='pt', **media).to(self.model.device)
        if 'pixel_values' in inputs:
            inputs['pixel_values'] = inputs['pixel_values'].to(self.model.dtype)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    def ask_image(self, question: str, image: Image.Image, *, max_new_tokens: int = 256) -> str:
        return self._answer(question, 'image', {'images': [image.convert('RGB')]}, max_new_tokens)

    def ask_frames(self, question: str, frames: Sequence[Image.Image], *, max_new_tokens: int = 256) -> str:
        if not frames:
            raise ValueError('Provide at least one ROI frame.')
        # A moving ROI changes size; the Mage video encoder requires one patch grid per clip.
        size = frames[0].size
        rgb = [ImageOps.pad(f.convert('RGB'), size) if f.size != size else f.convert('RGB') for f in frames]
        return self._answer(question, 'video', {'videos': [rgb]}, max_new_tokens)

    def ask_video(self, question: str, path: str | Path, *, num_frames: int = 16, max_new_tokens: int = 256) -> str:
        if num_frames < 1 or not Path(path).is_file():
            raise ValueError('Provide an existing video and a positive num_frames.')
        return self._answer(question, 'video', {'videos': [str(path)], 'num_frames': num_frames}, max_new_tokens)
