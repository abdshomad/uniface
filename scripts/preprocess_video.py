#!/usr/bin/env python3
"""Pre-process all 17 UniFace video features for a YouTube video on CUDA GPU.

Uses the exact same default options as the web UI so every processed MP4
is immediately served from disk cache when a user clicks Run.

Usage:
    .venv/bin/python scripts/preprocess_video.py
    .venv/bin/python scripts/preprocess_video.py --url https://www.youtube.com/watch?v=TcBJ8EmIhYk --duration 0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app import UniFaceService  # noqa: E402
from video_pipeline import (  # noqa: E402
    DEFAULT_CLIP_DURATION,
    DEFAULT_CLIP_START,
    DEFAULT_YOUTUBE_URL,
    download_youtube_video,
    ensure_clip,
    process_video_feature,
)

# Exact defaults sent by web/index.html for each feature
ALL_FEATURES: list[tuple[str, dict]] = [
    ('detect', {'model': 'retinaface'}),
    ('landmarks', {'model': 'landmark106'}),
    ('facemesh', {'mode': 'partial'}),
    ('quality', {}),
    ('parse', {}),
    ('segment', {}),
    ('matting', {'model': 'modnet'}),
    ('headpose', {'draw_type': 'cube'}),
    ('gaze', {}),
    ('demographics', {'model': 'fairface'}),
    ('emotion', {}),
    ('facestate', {}),
    ('spoofing', {}),
    ('verify', {'model': 'arcface', 'threshold': 0.4}),
    ('vector_store', {'model': 'arcface', 'threshold': 0.4}),
    ('track', {}),
    ('anonymize', {'method': 'pixelate'}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description='Pre-process all 17 UniFace video features on GPU.')
    parser.add_argument('--url', default=DEFAULT_YOUTUBE_URL, help='YouTube URL or video ID')
    parser.add_argument('--start', type=float, default=DEFAULT_CLIP_START, help='Clip start in seconds')
    parser.add_argument('--duration', type=float, default=DEFAULT_CLIP_DURATION, help='Clip duration (0 = full video)')
    parser.add_argument('--force', action='store_true', help='Re-process even if cached')
    args = parser.parse_args()

    print(f'[1/3] Ensuring YouTube video is downloaded: {args.url}', flush=True)
    meta = download_youtube_video(args.url)
    video_id = meta['video_id']
    print(f'      Video ready: {video_id} ({meta["width"]}x{meta["height"]}, {meta["duration"]}s)', flush=True)

    print(f'[2/3] Ensuring H.264 clip (start={args.start}s, duration={args.duration}s)...', flush=True)
    clip = ensure_clip(video_id, start_sec=args.start, duration_sec=args.duration)
    print(f'      Clip ready: {clip["original_url"]} ({clip["duration"]}s @ {clip["fps"]}fps)', flush=True)

    print('[3/3] Initializing UniFaceService on CUDA GPU...', flush=True)
    service = UniFaceService()
    service.load()

    t_all = time.perf_counter()
    total = len(ALL_FEATURES)
    for idx, (feature, opts) in enumerate(ALL_FEATURES, start=1):
        print(f'[{idx:2d}/{total}] Processing {feature:14s} opts={opts} ...', flush=True)
        res = process_video_feature(
            service=service,
            video_id=video_id,
            feature=feature,
            start_sec=args.start,
            duration_sec=args.duration,
            options=opts,
            force=args.force,
        )
        status = 'CACHED' if res.get('cached') else f'{res["processing_sec"]}s ({res["processing_fps"]} fps)'
        print(
            f'        DONE {feature:14s} frames={res["frames_processed"]} '
            f'faces={res["total_face_detections"]} -> {status}',
            flush=True,
        )

    total_min = (time.perf_counter() - t_all) / 60.0
    print(f'\nAll {total} features pre-processed for {video_id} in {total_min:.2f} min.', flush=True)


if __name__ == '__main__':
    main()
