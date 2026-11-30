"""Inspect the single ROI enclosing both detected anchor boxes.

Run: uv run python gradio_pages/roi_by_bboxes_merge.py
"""

import argparse
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO
from utils.time_span import TimeSpan


WEIGHTS = Path(__file__).resolve().parents[1] / 'direct_and_side.pt'
COMPONENTS = {'spray', 'discharge_coupling'}
PANE_W, PANE_H = 640, 480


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


@lru_cache(maxsize=1)
def detector():
    model = YOLO(str(WEIGHTS))
    if model.task != 'detect' or not {'truck_front', *COMPONENTS} <= set(model.names.values()):
        raise gr.Error('direct_and_side.pt must detect truck_front, spray and discharge_coupling.')
    return model


def inspect_frame(frame, confidence):
    model = detector()
    result = model.predict(frame, conf=confidence, imgsz=640, verbose=False)[0]
    original = result.plot(img=frame.copy(), masks=False)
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


def render_interval(path, rate, confidence, span, destination, progress):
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
        canvas = np.zeros((PANE_H, 2 * PANE_W, 3), dtype=np.uint8)
        cmd = ['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
               '-s',f'{2*PANE_W}x{PANE_H}','-r',str(rate),'-i','pipe:0','-an','-c:v','libx264',
               '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)]
        idx = sample = first
        count = misses = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            while (stop is None or idx < stop) and cap.grab():
                if idx == sample:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise gr.Error('Could not decode a selected video frame.')
                    crop, original, _ = inspect_frame(frame, confidence)
                    if crop is None:
                        misses += 1
                    fit_pane(canvas[:, :PANE_W], crop)
                    fit_pane(canvas[:, PANE_W:], original)
                    encoder.stdin.write(memoryview(canvas))
                    count += 1
                    sample = first + math.floor(count * fps / rate + 1e-9)
                    progress(min(sample-first, stop-first)/(stop-first) if stop is not None else None,
                             desc=f'Processed {count} sampled frames')
                idx += 1
        if not count or encoder.returncode:
            raise gr.Error('Could not render this interval.')
        return f'{count} samples at {rate:g} FPS; {misses} without a unique anchor pair.'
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
        run = gr.Button('Show merged ROI', variant='primary')
        status = gr.Markdown('Ready. Select a source and click **Show merged ROI**.', min_height=80)
        with gr.Row():
            image = gr.Image(label='Merged ROI', scale=1, height=360, interactive=False, format='png', visible=False)
            original_image = gr.Image(label='Original frame with bounding boxes', scale=1, height=360,
                                      interactive=False, visible=False, format='png')
        video = gr.Video(label='Left: merged ROI   |   Right: labelled source', interactive=False, visible=False)

        def analyze(path, target, start, duration, confidence, progress=gr.Progress()):
            if not path:
                raise gr.Error('Upload an image or video first.')
            progress(0, desc='Preparing detector and source…')
            if cv2.haveImageReader(str(path)):
                frame = cv2.imread(str(path))
                if frame is None:
                    raise gr.Error('Could not decode the image.')
                crop, original, message = inspect_frame(frame, confidence)
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop is not None else np.zeros_like(frame)
                return (gr.update(value=rgb,visible=True),
                        gr.update(value=cv2.cvtColor(original, cv2.COLOR_BGR2RGB),visible=True),
                        gr.update(value=None,visible=False), message)
            try:
                span = TimeSpan(TimeSpan.parse_hms(start.strip()), TimeSpan.parse_hms(duration.strip()) or None)
            except argparse.ArgumentTypeError as exc:
                raise gr.Error(str(exc)) from exc
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / 'merged-roi.mp4'
                message = render_interval(path,target,confidence,span,dest,progress)
                progress(1, desc='Preparing playback…')
                clip = video.move_resource_to_block_cache(str(dest))
            return gr.update(value=None,visible=False), gr.update(value=None,visible=False), gr.update(value=clip,visible=True), message

        run.click(analyze, [source,target,start,duration,conf], [image,original_image,video,status],
                  show_progress='full', show_progress_on=status, concurrency_limit=1)
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', default=7863, type=int)
    args = parser.parse_args()
    build_app().launch(server_name=args.host, server_port=args.port)
