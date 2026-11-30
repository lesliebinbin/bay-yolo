"""Ask Mage-VL a question about a local image or video using cached weights."""

import argparse
import os
from pathlib import Path

from PIL import Image

from huggingface_inferences.mage_vl import DEFAULT_MODEL, MageVL, parse_gpu_ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument('--image', type=Path)
    media.add_argument('--video', type=Path)
    parser.add_argument('--model', default=os.environ.get('MAGE_VL_MODEL', DEFAULT_MODEL),
                        help='Cached model ID or local checkpoint directory')
    parser.add_argument('--question', required=True)
    parser.add_argument('--num-frames', type=int, default=16, help='Frames to sample across the video')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--gpus', nargs='+', metavar='ID',
                        help='CUDA GPU indices, e.g. 1 or 0,1. Overrides CUDA_VISIBLE_DEVICES for this run.')
    args = parser.parse_args(argv)
    if not (args.image or args.video).is_file():
        parser.error(f'Input file not found: {args.image or args.video}')
    if not args.question.strip() or min(args.num_frames, args.max_new_tokens) < 1:
        parser.error('Provide a nonempty question and positive frame/token counts.')
    if args.gpus:
        value = ' '.join(args.gpus).strip()
        try:
            ids = parse_gpu_ids(value)
        except ValueError as exc:
            parser.error(str(exc))
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, ids))
        # Set visibility before importing torch or initializing the model.
        import torch

        if torch.cuda.device_count() != len(ids) or not torch.cuda.is_available():
            parser.error(f'Not all requested CUDA GPUs are available: {value}')
    runner = MageVL(args.model)
    if args.image:
        with Image.open(args.image) as image:
            print(runner.ask_image(args.question, image, max_new_tokens=args.max_new_tokens))
    else:
        print(runner.ask_video(args.question, args.video, num_frames=args.num_frames, max_new_tokens=args.max_new_tokens))
