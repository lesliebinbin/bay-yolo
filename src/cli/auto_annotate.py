"""Pre-annotate CVAT tasks with a local Ultralytics 2D object detector."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

from cvat_sdk import make_client, models
from cvat_sdk.core.proxies.annotations import AnnotationUpdateAction
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO


def task_ids(value):
    try:
        ids = [int(part.strip()) for part in value.split(',')]
    except ValueError:
        ids = []
    if not ids or min(ids) < 1 or len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError('expected distinct positive task IDs, e.g. 4,5,6')
    return ids


def label_map(task, names):
    labels = {label.name: label for label in task.get_labels()}
    missing = sorted(set(names.values()) - labels.keys())
    extra = sorted(labels.keys() - set(names.values()))
    incompatible = [label.name for label in labels.values() if label.type not in ('any', 'rectangle')]
    if missing or extra or incompatible:
        raise ValueError(f'Task {task.id}: label mismatch: missing in CVAT={missing}, '
                         f'only in CVAT={extra}, incompatible with rectangles={incompatible}')
    return {i: labels[name].id for i, name in names.items()}


def occupied_labels(task):
    """Preserve reviewed work, including frames covered by an interpolated track."""
    data = task.get_annotations()
    occupied = defaultdict(set)
    for shape in data.shapes:
        occupied[shape.frame].add(shape.label_id)
    for track in data.tracks:
        keys = sorted(track.shapes, key=lambda key: key.frame)
        for i, key in enumerate(keys):
            if not key.outside:
                end = keys[i + 1].frame if i + 1 < len(keys) else task.size
                for frame in range(key.frame, end):
                    occupied[frame].add(track.label_id)
    return occupied


def predict(model, task, frame, args):
    with task.get_frame(frame, quality='original') as stream, Image.open(stream) as im:
        result = model.predict(im.convert('RGB'), device=args.device, imgsz=args.imgsz,
                               conf=args.conf, verbose=False)[0]
    if result.boxes is None:
        raise ValueError(f'Model returned no box output on task {task.id}, frame {frame}')
    return result.boxes.cpu()


def run(args):
    if not args.model.is_file() or args.model.suffix.lower() != '.pt':
        raise ValueError(f'Expected a local Ultralytics .pt checkpoint: {args.model}')
    token = os.environ.get('CVAT_ACCESS_TOKEN')
    if not token:
        raise ValueError('Set CVAT_ACCESS_TOKEN for the CVAT account that can edit these tasks.')
    model = YOLO(str(args.model))
    if model.task != 'detect':
        raise ValueError(f'Expected a detection model, got {model.task!r}.')
    names = model.names
    if not names or len(set(names.values())) != len(names):
        raise ValueError('Model class names must be nonempty and distinct.')
    with make_client(args.url, access_token=token) as client:
        plans = []
        for task_id in args.tasks:
            task = client.tasks.retrieve(task_id)
            if str(task.dimension) != '2d' or not task.size:
                raise ValueError(f'Task {task.id} must contain 2D images or video frames.')
            mapping = label_map(task, names)
            deleted = set(task.get_meta().deleted_frames)
            frames = [f for f in range(task.size) if f not in deleted]
            if not frames:
                raise ValueError(f'Task {task.id} has no active frames.')
            probe = predict(model, task, frames[0], args)
            plans.append((task, mapping, frames, probe))
            print(f'Checked task {task.id} ({task.name}): {len(frames)} frames; '
                  f'{", ".join(names.values())}; frame {frames[0]}: {len(probe)} detections.')
        if args.check_only:
            return

        for task, mapping, frames, probe in plans:
            occupied = occupied_labels(task)
            shapes = []
            for frame in tqdm(frames, desc=f'Task {task.id}', unit='frame'):
                if occupied[frame].issuperset(mapping.values()):
                    continue
                boxes = probe if frame == frames[0] else predict(model, task, frame, args)
                for cls, coords, score in zip(boxes.cls.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist()):
                    label_id = mapping[int(cls)]
                    if label_id not in occupied[frame]:
                        shapes.append(models.LabeledShapeRequest(type='rectangle', frame=frame,
                                      label_id=label_id, points=coords, score=score, source='auto'))
            if shapes:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes),
                                        action=AnnotationUpdateAction.CREATE)
            print(f'Task {task.id}: added {len(shapes)} automatic rectangles.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='Local detection checkpoint (.pt)')
    parser.add_argument('--tasks', required=True, type=task_ids, help='Comma-separated CVAT task IDs')
    parser.add_argument('--url', default=os.environ.get('CVAT_URL', 'http://localhost:8080'))
    parser.add_argument('--device', default=None, help='Ultralytics device, e.g. 0 or cpu')
    parser.add_argument('--conf', type=float, default=0.25, help='Minimum detection confidence')
    parser.add_argument('--imgsz', type=int, default=960, help='Inference image size')
    parser.add_argument('--check-only', action='store_true', help='Check all tasks and run one inference each; no uploads')
    args = parser.parse_args(argv)
    if not 0 <= args.conf <= 1 or args.imgsz <= 0:
        parser.error('--conf must be in [0,1] and --imgsz must be positive')
    try:
        run(args)
    except ValueError as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
