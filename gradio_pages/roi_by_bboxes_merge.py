"""Inspect the single ROI enclosing both detected anchor boxes.

Run: uv run python gradio_pages/roi_by_bboxes_merge.py
"""

import argparse
import gc
import math
import subprocess
import tempfile
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO
import torch
from huggingface_inferences.mage_vl import MageVL, parse_gpu_ids
from utils.time_span import TimeSpan
from utils.image_captioning import DEFAULT_CAPTION_REGION, stamp_caption
from utils.roi import parse_yolo_roi


WEIGHTS = Path(__file__).resolve().parents[1] / 'direct_and_side.pt'
COMPONENTS = {'spray', 'discharge_coupling'}
PANE_W, PANE_H = 640, 480
SHOW = 'Show merged ROI'
BROADCAST = 'Broadcast ROI details'
CAPTION = 'ROI Details Captioning'


_mage = None
_mage_gpus = None


def narrator(gpus, progress):
    # Execute is serialized. Release the previous placement before loading another.
    global _mage, _mage_gpus
    if _mage is None or _mage_gpus != gpus:
        progress(0, desc=f'Loading Mage on GPU {",".join(map(str, gpus))}…')
        if _mage is not None:
            _mage = _mage_gpus = None
            gc.collect()
            torch.cuda.empty_cache()
        _mage = MageVL(gpus=gpus)
        _mage_gpus = gpus
    return _mage


def fit_pane(pane, image):
    """Fill as much of an equal-sized pane as possible without clipping or stretching."""
    pane.fill(0)
    if image is None:
        return
    h, w = image.shape[:2]
    ph, pw = pane.shape[:2]
    scale = min(pw / w, ph / h)
    dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (pw - dw) // 2, (ph - dh) // 2
    pane[y:y+dh, x:x+dw] = cv2.resize(image, (dw, dh), interpolation=(
        cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR))
    return pane[y:y+dh, x:x+dw]


@lru_cache(maxsize=1)
def detector():
    model = YOLO(str(WEIGHTS))
    if model.task != 'detect' or not {'truck_front', *COMPONENTS} <= set(model.names.values()):
        raise gr.Error('direct_and_side.pt must detect truck_front, spray and discharge_coupling.')
    return model


def inspect_frame(frame, confidence, *, annotate=True):
    model = detector()
    result = model.predict(frame, conf=confidence, imgsz=640, verbose=False)[0]
    original = result.plot(img=frame.copy(), masks=False) if annotate else None
    chosen = []
    height, width = frame.shape[:2]
    for box in result.boxes:
        name = model.names[int(box.cls.item())]
        left, top, right, bottom = box.xyxy[0].tolist()
        coords = np.clip([math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)],
                         0, [width,height,width,height]).tolist()
        x,y,X,Y = coords
        if x >= X or y >= Y:
            continue
        chosen.append((name, coords))
    boxes = dict(chosen)
    if len(chosen) != 2 or 'truck_front' not in boxes or not COMPONENTS.intersection(boxes):
        return None, original, f'No unique anchor pair ({len(chosen)} boxes).'
    component = next(iter(COMPONENTS.intersection(boxes)))
    a, b = boxes['truck_front'], boxes[component]
    x, y = min(a[0], b[0]), min(a[1], b[1])
    X, Y = max(a[2], b[2]), max(a[3], b[3])
    if original is not None:
        cv2.rectangle(original, (x,y), (X-1,Y-1), (255,255,255), 2)
    return frame[y:Y, x:X], original, f'truck_front + {component}: ROI ({x}, {y}) to ({X}, {Y}).'


def video_properties(path):
    hidden = gr.update(value=None, visible=False, interactive=False)
    if not path or cv2.haveImageReader(str(path)):
        return gr.update(value='', visible=False), hidden
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            return gr.update(value='Could not read source FPS', visible=True), hidden
        return gr.update(value=f'{fps:.6g}', visible=True), gr.update(
            value=min(2., fps), maximum=fps, visible=True, interactive=True)
    finally:
        cap.release()


def caption_windows(samples, window, stride, describe, region):
    """Delay output one window so the newest valid caption starts on its first sample."""
    pending = deque()
    answer = ''
    start = end = 0
    fade_frames = min(stride, (window + 1) // 2)

    def pop_frame(index):
        clean = pending.popleft()
        if clean is None or not answer or not start <= index < end:
            return clean
        opacity = min(1.0, (index - start + 1) / fade_frames)
        return stamp_caption(clean, answer, region, opacity=opacity)

    count = 0
    for count, clean in enumerate(samples, start=1):
        pending.append(clean)
        if len(pending) < window:
            continue
        first = count - window
        if first % stride == 0 and all(frame is not None for frame in pending):
            description = describe(first, list(pending))
            if description != answer or first >= end:
                start = first
            answer, end = description, count
        yield pop_frame(first)
    while pending:
        yield pop_frame(count - len(pending))


def render_interval(path, rate, confidence, span, destination, progress, *, roi_only=False, caption_samples=None):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise gr.Error('Could not read the source video.')
        if rate is None or not math.isfinite(rate) or not 0 < rate <= fps:
            raise gr.Error(f'Target FPS must be positive and at most the source FPS ({fps:.6g}).')
        first = math.ceil(span.effective_start * fps - 1e-9)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stop = total if total > 0 else None
        if total > 0 and first >= total:
            raise gr.Error('Start time is outside the source video.')
        if span.duration_sec is not None:
            end = math.ceil((span.effective_start + span.duration_sec) * fps - 1e-9)
            stop = end if stop is None else min(end, stop)
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise gr.Error('Could not seek to the start time.')
        width = PANE_W if roi_only else 2 * PANE_W
        canvas = np.zeros((PANE_H, width, 3), dtype=np.uint8)
        samples = []  # source timestamp and ROI validity, not full-resolution frames
        cmd = ['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
               '-s',f'{width}x{PANE_H}','-r',str(rate),'-i','pipe:0','-an','-c:v','libx264',
               '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)]
        count = misses = 0
        def sampled_frames():
            nonlocal count, misses
            idx = sample = first
            while (stop is None or idx < stop) and cap.grab():
                if idx == sample:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise gr.Error('Could not decode a selected video frame.')
                    crop, original, _ = inspect_frame(frame, confidence, annotate=not roi_only)
                    if crop is None:
                        misses += 1
                    fitted = fit_pane(canvas[:, :PANE_W], crop)
                    if caption_samples is not None:
                        yield Image.fromarray(cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)) if fitted is not None else None
                    else:
                        if roi_only:
                            samples.append((idx / fps, crop is not None))
                        else:
                            fit_pane(canvas[:, PANE_W:], original)
                        yield canvas
                    count += 1
                    sample = first + math.floor(count * fps / rate + 1e-9)
                    progress(min(sample-first, stop-first)/(stop-first) if stop is not None else None,
                             desc=f'Processed {count} sampled frames')
                idx += 1
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            if caption_samples is None:
                for frame in sampled_frames():
                    encoder.stdin.write(memoryview(frame))
            else:
                for rendered in caption_samples(sampled_frames()):
                    bgr = cv2.cvtColor(np.asarray(rendered), cv2.COLOR_RGB2BGR) if rendered is not None else None
                    fit_pane(canvas, bgr)
                    encoder.stdin.write(memoryview(canvas))
        if not count or encoder.returncode:
            raise gr.Error('Could not render this interval.')
        return f'{count} samples at {rate:g} FPS; {misses} without a unique anchor pair.', samples
    finally:
        cap.release()


def broadcast_windows(clip, samples, window, stride):
    """Read the ROI-only preview once; keep at most one window of RGB frames."""
    cap = cv2.VideoCapture(str(clip))
    frames = deque(maxlen=window)
    try:
        for i, (_, valid) in enumerate(samples):
            ok, frame = cap.read()
            if not ok:
                raise gr.Error(f'Could not decode merged ROI sample {i}.')
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) if valid else None)
            first = i + 1 - window
            if first < 0 or first % stride:
                continue
            prefix = f'[{TimeSpan.format_hms(samples[first][0])} – {TimeSpan.format_hms(samples[i][0])}] frames {first}–{i}'
            yield prefix, None if any(f is None for f in frames) else list(frames)
    finally:
        cap.release()


def build_app():
    with gr.Blocks(title='Merged ROI viewer', delete_cache=(86400,86400)) as app:
        gr.Markdown('## Merged ROI viewer\nThe smallest rectangle enclosing the truck front and '
                    'the spray or discharge coupling. Left: fitted ROI (black without a unique pair). '
                    'Right: labelled original with the merged outline in white. For video, use the player controls for both views.')
        source = gr.File(label='Source image or video', file_types=['image','video'], type='filepath')
        with gr.Row():
            properties = gr.Textbox(label='Source FPS', visible=False, interactive=False)
            target = gr.Number(label='Target processing FPS', visible=False, interactive=False, minimum=0)
            conf = gr.Slider(.01,.95,value=.25,step=.01,label='Detection confidence')
        source.change(video_properties, source, [properties, target], queue=False)
        with gr.Row():
            start = gr.Textbox(value='00:00:00', label='Video start (HH:MM:SS)')
            duration = gr.Textbox(value='00:00:10', label='Video duration (HH:MM:SS; zero = to end)',
                                   info='Time controls are ignored for images.')
        mode = gr.Radio([SHOW, BROADCAST, CAPTION], value=SHOW, label='Mode')
        with gr.Group(visible=False) as broadcast_options:
            prompt = gr.Textbox(label='Prompt for each window', lines=2,
                                value='Describe the visible actions of any engineers. If no action can be determined, say so.')
            with gr.Row():
                gpu_field = gr.Textbox(label='Mage GPUs', value='0', info='Visible CUDA indices, e.g. 0, 1, or 0,1.')
                tokens = gr.Number(label='Max new tokens', value=48, minimum=1, precision=0)
                window = gr.Number(label='Frames per window', value=4, minimum=1, precision=0)
                stride = gr.Number(label='Stride (sampled frames)', value=2, minimum=1, precision=0)
            gr.Markdown('Only full windows are processed. Timestamps refer to the first and last samples in the original video.')
            caption_box = gr.Textbox(label='Caption region (x_center y_center width height)',
                                     value=DEFAULT_CAPTION_REGION, visible=False,
                                     info='Text is bottom-centered in this region of the merged ROI. Captions fade in at the start of each valid window; a newer caption replaces the previous one.')
        mode.change(lambda choice: (gr.update(visible=choice != SHOW), gr.update(visible=choice == CAPTION)),
                    mode, [broadcast_options, caption_box], queue=False)
        run = gr.Button('Execute', variant='primary')
        status = gr.Markdown('Ready. Select a source and click **Execute**.', min_height=80)
        with gr.Row():
            image = gr.Image(label='Merged ROI', scale=1, height=360, interactive=False, format='png', visible=False)
            original_image = gr.Image(label='Original frame with bounding boxes', scale=1, height=360,
                                      interactive=False, visible=False, format='png')
        video = gr.Video(label='Left: merged ROI   |   Right: labelled source', interactive=False, visible=False)
        with gr.Row():
            with gr.Column(scale=1):
                roi_clip = gr.Video(label='Clean merged ROI', visible=False, interactive=False, height=360)
                roi_image = gr.Image(label='Clean merged ROI', visible=False, interactive=False, height=360)
            with gr.Column(scale=1):
                transcript = gr.Textbox(label='Broadcast transcript', lines=15, max_lines=15, interactive=False, visible=False)

        def analyze(path, target, start, duration, confidence, choice, prompt, tokens, window, stride, gpu_field, caption_box, progress=gr.Progress()):
            if not path:
                raise gr.Error('Upload an image or video first.')
            broadcast = choice == BROADCAST
            captioning = choice == CAPTION
            if broadcast or captioning:
                try:
                    gpus = parse_gpu_ids(gpu_field)
                    if captioning:
                        region = parse_yolo_roi(caption_box)
                except ValueError as exc:
                    raise gr.Error(str(exc)) from exc
                if max(gpus) >= torch.cuda.device_count():
                    raise gr.Error(f'Requested Mage GPU unavailable. Visible GPU count: {torch.cuda.device_count()}.')
                if not prompt.strip() or any(v is None or v < 1 or int(v) != v for v in (tokens,window,stride)):
                    raise gr.Error('Enter a prompt and positive whole numbers for tokens, frames, and stride.')
                tokens, window, stride = map(int, (tokens, window, stride))
            hide = gr.update(value=None, visible=False)
            def show(value):
                return gr.update(value=value, visible=True)
            yield hide, hide, hide, hide, hide, show('') if broadcast else hide, 'Preparing input…'
            progress(0, desc='Preparing detector and source…')
            if cv2.haveImageReader(str(path)):
                frame = cv2.imread(str(path))
                if frame is None:
                    raise gr.Error('Could not decode the image.')
                crop, original, message = inspect_frame(frame, confidence, annotate=choice == SHOW)
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop is not None else np.zeros_like(frame)
                if captioning:
                    if crop is not None:
                        clean = Image.fromarray(rgb)
                        answer = narrator(gpus, progress).ask_image(prompt, clean, max_new_tokens=tokens)
                        rgb = np.asarray(stamp_caption(clean, answer, region))
                    yield gr.update(value=rgb, visible=True, label='Captioned merged ROI'), hide, hide, hide, hide, hide, message
                elif broadcast:
                    yield hide, hide, hide, hide, show(rgb), show(''), 'Inspecting ROI…'
                    answer = narrator(gpus, progress).ask_image(prompt, Image.fromarray(rgb), max_new_tokens=tokens) if crop is not None else message
                    yield (gr.skip(),)*5 + (show(answer), message)
                else:
                    yield gr.update(value=rgb, visible=True, label='Merged ROI'), show(cv2.cvtColor(original, cv2.COLOR_BGR2RGB)), hide, hide, hide, hide, message
                return
            try:
                span = TimeSpan(TimeSpan.parse_hms(start.strip()), TimeSpan.parse_hms(duration.strip()) or None)
            except argparse.ArgumentTypeError as exc:
                raise gr.Error(str(exc)) from exc
            with tempfile.TemporaryDirectory() as tmp:
                if captioning:
                    dest = Path(tmp) / 'captioned-roi.mp4'
                    stamped = 0

                    def describe(first, clean_frames):
                        nonlocal stamped
                        runner = narrator(gpus, progress)
                        progress(None, desc=f'Captioning samples {first}–{first + window - 1}…')
                        answer = runner.ask_frames(prompt, clean_frames, max_new_tokens=tokens)
                        stamped += 1
                        return answer

                    def caption_samples(frames):
                        return caption_windows(frames, window, stride, describe, region)

                    message, _ = render_interval(path, target, confidence, span, dest, progress,
                                                 roi_only=True, caption_samples=caption_samples)
                    clip = video.move_resource_to_block_cache(str(dest))
                    yield hide, hide, gr.update(value=clip, visible=True, label='Captioned merged ROI'), hide, hide, hide, f'{message} Captioned {stamped} windows.'
                    return
                dest = Path(tmp) / 'merged-roi.mp4'
                message, samples = render_interval(path,target,confidence,span,dest,progress,roi_only=broadcast)
                clip = (roi_clip if broadcast else video).move_resource_to_block_cache(str(dest))
                if not broadcast:
                    yield hide, hide, gr.update(value=clip, visible=True, label='Left: merged ROI | Right: labelled source'), hide, hide, hide, message
                    return
                total = max(0, 1 + (len(samples) - window) // stride)
                yield hide, hide, hide, show(clip), hide, show(''), message
                entries = []
                progress(0, desc=f'Analyzing {total} windows…')
                for prefix, frames in broadcast_windows(dest, samples, window, stride):
                    if frames is None:
                        answer = 'Skipped: missing merged ROI in this window.'
                    else:
                        runner = narrator(gpus, progress)
                        stage = f'Analyzing window {len(entries)+1} of {total} on GPU {gpu_field}…'
                        yield (gr.skip(),)*6 + (stage,)
                        progress(len(entries)/total, desc=stage)
                        answer = runner.ask_frames(prompt, frames, max_new_tokens=tokens)
                    entries.append(f'{prefix}\n{answer}')
                    progress(len(entries)/total, desc=f'Window {len(entries)} of {total}')
                    yield (gr.skip(),)*5 + (show('\n\n'.join(entries)), f'{message} Windows: {len(entries)}/{total}.')
                if not total:
                    yield (gr.skip(),)*5 + (show('No full window. Increase duration or reduce frames per window.'), message)

        run.click(analyze, [source,target,start,duration,conf,mode,prompt,tokens,window,stride,gpu_field,caption_box],
                  [image,original_image,video,roi_clip,roi_image,transcript,status],
                  show_progress='full', show_progress_on=status, concurrency_limit=1)
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', default=7863, type=int)
    args = parser.parse_args()
    build_app().launch(server_name=args.host, server_port=args.port)
