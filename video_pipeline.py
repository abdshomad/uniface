"""YouTube video download, clip caching, and GPU-only UniFace video processing."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import cv2
import numpy as np

from uniface import FAISS, BlurFace, BYTETracker, compute_similarity
from uniface.draw import (
    draw_detections,
    draw_gaze,
    draw_head_pose,
    draw_mesh,
    draw_quality_score,
    draw_text_label,
    draw_tracks,
    vis_parsing_maps,
)

REPO_ROOT = Path(__file__).resolve().parent
MEDIA_ROOT = REPO_ROOT / 'media'
VIDEOS_DIR = MEDIA_ROOT / 'videos'
CLIPS_DIR = MEDIA_ROOT / 'clips'
PROCESSED_DIR = MEDIA_ROOT / 'processed'

DEFAULT_YOUTUBE_URL = os.getenv('DEFAULT_YOUTUBE_URL', 'https://www.youtube.com/watch?v=TcBJ8EmIhYk')
DEFAULT_CLIP_START = float(os.getenv('DEFAULT_CLIP_START', '0'))
DEFAULT_CLIP_DURATION = float(os.getenv('DEFAULT_CLIP_DURATION', '0'))

YT_ID_RE = re.compile(
    r'(?:youtube\.com/(?:watch\?.*v=|shorts/|embed/)|youtu\.be/)([A-Za-z0-9_-]{11})'
)


def _ensure_dirs() -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _find_yt_dlp() -> str:
    env_bin = os.getenv('YT_DLP_BIN')
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in (
        shutil.which('yt-dlp'),
        '/home/aiserver/miniconda3/bin/yt-dlp',
        '/usr/local/bin/yt-dlp',
        '/usr/bin/yt-dlp',
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError('yt-dlp binary not found on host.')


def _find_ffmpeg() -> str:
    path = shutil.which('ffmpeg') or '/usr/bin/ffmpeg'
    if not Path(path).exists():
        raise RuntimeError('ffmpeg binary not found on host.')
    return path


def _find_ffprobe() -> str:
    path = shutil.which('ffprobe') or '/usr/bin/ffprobe'
    if not Path(path).exists():
        raise RuntimeError('ffprobe binary not found on host.')
    return path


def extract_youtube_id(url: str) -> str:
    """Extract the 11-character YouTube video ID from a URL or raw ID."""
    clean = url.strip()
    if re.fullmatch(r'[A-Za-z0-9_-]{11}', clean):
        return clean
    match = YT_ID_RE.search(clean)
    if not match:
        raise ValueError(f'Invalid YouTube URL: {url!r}')
    return match.group(1)


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read width, height, fps, codec, and duration via ffprobe."""
    cmd = [
        _find_ffprobe(),
        '-v',
        'error',
        '-select_streams',
        'v:0',
        '-show_entries',
        'stream=width,height,r_frame_rate,codec_name',
        '-show_entries',
        'format=duration',
        '-of',
        'json',
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    stream = (data.get('streams') or [{}])[0]
    fmt = data.get('format') or {}
    fps_raw = stream.get('r_frame_rate', '30/1')
    num, _, den = fps_raw.partition('/')
    fps = float(num) / float(den) if den and float(den) > 0 else float(num or 30.0)
    return {
        'width': int(stream.get('width', 0)),
        'height': int(stream.get('height', 0)),
        'fps': round(fps, 3),
        'codec': stream.get('codec_name', 'unknown'),
        'duration': round(float(fmt.get('duration', 0.0)), 2),
    }


def download_youtube_video(url: str) -> dict[str, Any]:
    """Download a YouTube video once (<=720p MP4) and return cached metadata."""
    _ensure_dirs()
    video_id = extract_youtube_id(url)
    canonical_url = f'https://www.youtube.com/watch?v={video_id}'
    video_path = VIDEOS_DIR / f'{video_id}.mp4'
    meta_path = VIDEOS_DIR / f'{video_id}.json'

    if video_path.exists() and video_path.stat().st_size > 0:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            meta['cached'] = True
            return meta
        info = probe_video(video_path)
        meta = {
            'video_id': video_id,
            'url': canonical_url,
            'title': video_id,
            'video_url': f'/media/videos/{video_id}.mp4',
            **info,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        meta['cached'] = True
        return meta

    yt_dlp = _find_yt_dlp()
    tmp_path = VIDEOS_DIR / f'{video_id}.download.mp4'
    if tmp_path.exists():
        tmp_path.unlink()

    # Fetch title (best-effort)
    title = video_id
    try:
        title_out = subprocess.check_output(
            [yt_dlp, '--get-title', '--no-warnings', canonical_url],
            text=True,
            timeout=30,
        ).strip()
        if title_out:
            title = title_out.splitlines()[0]
    except Exception:
        pass

    cmd = [
        yt_dlp,
        '-f',
        'bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]',
        '--merge-output-format',
        'mp4',
        '-o',
        str(tmp_path),
        canonical_url,
    ]
    subprocess.run(cmd, check=True, timeout=300)
    if not tmp_path.exists():
        raise RuntimeError(f'yt-dlp completed but output file missing for {video_id}')
    os.replace(tmp_path, video_path)

    info = probe_video(video_path)
    meta = {
        'video_id': video_id,
        'url': canonical_url,
        'title': title,
        'video_url': f'/media/videos/{video_id}.mp4',
        **info,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    meta['cached'] = False
    return meta


def list_downloaded_videos() -> list[dict[str, Any]]:
    """Return metadata for all locally cached YouTube videos."""
    _ensure_dirs()
    items: list[dict[str, Any]] = []
    for mp4 in sorted(VIDEOS_DIR.glob('*.mp4')):
        if mp4.name.endswith('.download.mp4'):
            continue
        vid = mp4.stem
        meta_path = VIDEOS_DIR / f'{vid}.json'
        if meta_path.exists():
            items.append(json.loads(meta_path.read_text(encoding='utf-8')))
        else:
            info = probe_video(mp4)
            meta = {
                'video_id': vid,
                'url': f'https://www.youtube.com/watch?v={vid}',
                'title': vid,
                'video_url': f'/media/videos/{vid}.mp4',
                **info,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
            items.append(meta)
    return items


def ensure_clip(video_id: str, start_sec: float = 0.0, duration_sec: float = 0.0) -> dict[str, Any]:
    """Create (or reuse cached) browser-playable H.264 MP4 clip.

    Pass ``duration_sec <= 0`` to process the entire video from ``start_sec`` to the end.
    """
    _ensure_dirs()
    src_path = VIDEOS_DIR / f'{video_id}.mp4'
    if not src_path.exists():
        raise FileNotFoundError(f'Video {video_id!r} is not downloaded yet.')

    start_sec = max(0.0, round(float(start_sec), 2))
    duration_sec = max(0.0, round(float(duration_sec), 2))
    dur_tag = 'full' if duration_sec <= 0 else f'{duration_sec:.2f}'
    clip_name = f'{video_id}_s{start_sec:.2f}_d{dur_tag}.mp4'
    clip_path = CLIPS_DIR / clip_name

    if not clip_path.exists() or clip_path.stat().st_size == 0:
        tmp_path = CLIPS_DIR / f'.tmp_{clip_name}'
        cmd = [
            _find_ffmpeg(),
            '-y',
            '-ss',
            str(start_sec),
            '-i',
            str(src_path),
        ]
        if duration_sec > 0:
            cmd.extend(['-t', str(duration_sec)])
        cmd.extend(
            [
                '-c:v',
                'libx264',
                '-preset',
                'veryfast',
                '-crf',
                '23',
                '-pix_fmt',
                'yuv420p',
                '-c:a',
                'aac',
                '-b:a',
                '128k',
                '-movflags',
                '+faststart',
                str(tmp_path),
            ]
        )
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        os.replace(tmp_path, clip_path)

    info = probe_video(clip_path)
    return {
        'clip_path': clip_path,
        'original_url': f'/media/clips/{clip_name}',
        'start_sec': start_sec,
        'duration_sec': duration_sec,
        **info,
    }


def _clip_box(bbox: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x1 = max(0, min(w - 1, int(round(float(bbox[0])))))
    y1 = max(0, min(h - 1, int(round(float(bbox[1])))))
    x2 = max(x1 + 1, min(w, int(round(float(bbox[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(bbox[3])))))
    return x1, y1, x2, y2


def _assign_track_ids(faces: list[Any], tracks: np.ndarray) -> list[Any]:
    if len(tracks) == 0 or not faces:
        return []
    tracked = []
    used: set[int] = set()
    for row in tracks:
        tx1, ty1, tx2, ty2, tid = row[:5]
        best_idx = -1
        best_iou = 0.0
        for idx, face in enumerate(faces):
            if idx in used:
                continue
            fx1, fy1, fx2, fy2 = face.bbox
            ix1, iy1 = max(tx1, fx1), max(ty1, fy1)
            ix2, iy2 = min(tx2, fx2), min(ty2, fy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_t = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
            area_f = max(0.0, fx2 - fx1) * max(0.0, fy2 - fy1)
            iou = inter / max(1e-6, area_t + area_f - inter)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            f = faces[best_idx]
            f.track_id = int(tid)
            tracked.append(f)
    return tracked


def _cache_key(
    video_id: str,
    feature: str,
    start_sec: float,
    duration_sec: float,
    options: dict[str, Any],
) -> str:
    payload = json.dumps(
        {
            'v': video_id,
            'f': feature,
            's': round(start_sec, 2),
            'd': round(duration_sec, 2),
            'o': options,
        },
        sort_keys=True,
    )
    digest = hashlib.sha1(payload.encode('utf-8')).hexdigest()[:12]
    return f'{video_id}_{feature}_{digest}'


def process_video_feature(
    service: Any,
    video_id: str,
    feature: str,
    start_sec: float = 0.0,
    duration_sec: float = 10.0,
    options: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Process a cached clip through any of the 15 UniFace features on GPU."""
    _ensure_dirs()
    feature = feature.strip().lower()
    opts = dict(options or {})

    clip_info = ensure_clip(video_id, start_sec=start_sec, duration_sec=duration_sec)
    clip_path: Path = clip_info['clip_path']
    key = _cache_key(video_id, feature, clip_info['start_sec'], clip_info['duration_sec'], opts)
    out_mp4 = PROCESSED_DIR / f'{key}.mp4'
    out_json = PROCESSED_DIR / f'{key}.json'

    if not force and out_mp4.exists() and out_json.exists() and out_mp4.stat().st_size > 0:
        result = json.loads(out_json.read_text(encoding='utf-8'))
        result['cached'] = True
        return result

    t0 = time.perf_counter()

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f'Failed to open clip {clip_path}')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0 or fps > 120:
        fps = 25.0

    # Prepare feature-specific models/state up front (all GPU-enforced by UniFaceService)
    detector = service.get_detector(opts.get('model') if feature == 'detect' else None)
    task_model: Any = None
    recognizer: Any = None
    tracker: BYTETracker | None = None
    blurrer: BlurFace | None = None
    faiss_store: FAISS | None = None
    enrolled_people: list[dict[str, Any]] = []
    ref_embedding: np.ndarray | None = None
    ref_thumb: np.ndarray | None = None

    threshold = float(opts.get('threshold', 0.4))
    mode = str(opts.get('mode', 'partial'))
    draw_type = str(opts.get('draw_type', 'cube'))
    method = str(opts.get('method', 'pixelate'))

    if feature == 'detect':
        pass
    elif feature == 'landmarks':
        lm_name = str(opts.get('model', 'landmark106')).lower()
        task_model = service.get_model(lm_name)
    elif feature == 'facemesh':
        task_model = service.get_model('facemesh')
    elif feature == 'quality':
        task_model = service.get_model('quality')
    elif feature == 'parse':
        task_model = service.get_model('bisenet')
    elif feature == 'segment':
        task_model = service.get_model('xseg')
    elif feature == 'matting':
        mat_name = str(opts.get('model', 'modnet')).lower()
        task_model = service.get_model(mat_name)
    elif feature == 'headpose':
        task_model = service.get_model('headpose')
    elif feature == 'gaze':
        task_model = service.get_model('gaze')
    elif feature == 'demographics':
        demo_name = str(opts.get('model', 'fairface')).lower()
        task_model = service.get_model(demo_name)
    elif feature == 'emotion':
        task_model = service.get_model('emotion')
    elif feature == 'facestate':
        task_model = service.get_model('face_state')
    elif feature == 'spoofing':
        task_model = service.get_model('spoofing')
    elif feature == 'verify':
        recognizer = service.get_recognizer(opts.get('model'))
    elif feature == 'vector_store':
        recognizer = service.get_recognizer(opts.get('model'))
        faiss_store = FAISS(embedding_size=512, db_path=str(PROCESSED_DIR / f'.idx_{key}'))
    elif feature == 'track':
        tracker = BYTETracker()
    elif feature == 'anonymize':
        blurrer = BlurFace(method=method)
    else:
        cap.release()
        raise ValueError(f'Unsupported video feature: {feature!r}')

    tmp_mp4 = PROCESSED_DIR / f'.tmp_{key}.mp4'
    tmp_err = PROCESSED_DIR / f'.tmp_{key}.ffmpeg.log'
    ffmpeg_cmd = [
        _find_ffmpeg(),
        '-y',
        '-loglevel',
        'error',
        '-f',
        'rawvideo',
        '-vcodec',
        'rawvideo',
        '-pix_fmt',
        'bgr24',
        '-s',
        f'{width}x{height}',
        '-r',
        f'{fps:.3f}',
        '-i',
        '-',
        '-i',
        str(clip_path),
        '-map',
        '0:v:0',
        '-map',
        '1:a?',
        '-c:v',
        'libx264',
        '-preset',
        'veryfast',
        '-crf',
        '23',
        '-pix_fmt',
        'yuv420p',
        '-c:a',
        'copy',
        '-shortest',
        '-movflags',
        '+faststart',
        str(tmp_mp4),
    ]
    err_fh = open(tmp_err, 'wb')
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=err_fh,
    )

    frames_processed = 0
    total_faces = 0
    unique_tracks: set[int] = set()
    sample_stats: dict[str, Any] = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames_processed += 1
            out_frame = frame.copy()

            if feature == 'matting':
                matte = task_model.predict(frame).astype(np.float32)
                if matte.ndim == 3:
                    matte = matte.squeeze()
                if matte.max() > 1.0:
                    matte = matte / 255.0
                matte = np.clip(matte, 0.0, 1.0)[..., None]
                bg = np.full_like(frame, (32, 23, 15))  # dark slate BGR
                out_frame = (frame.astype(np.float32) * matte + bg.astype(np.float32) * (1.0 - matte)).astype(np.uint8)
                sample_stats['avg_foreground_ratio'] = round(
                    (sample_stats.get('avg_foreground_ratio', 0.0) * (frames_processed - 1) + float(matte.mean()))
                    / frames_processed,
                    4,
                )
            else:
                faces = detector.detect(frame)
                total_faces += len(faces)

                if feature == 'detect':
                    draw_detections(image=out_frame, faces=faces, draw_score=True)

                elif feature == 'landmarks':
                    for face in faces:
                        pts = task_model.get_landmarks(frame, face.bbox)
                        for x, y in pts:
                            cv2.circle(out_frame, (int(round(float(x))), int(round(float(y)))), 2, (56, 189, 248), -1)

                elif feature == 'facemesh':
                    if faces:
                        results = task_model.predict(frame, faces)
                        for res in results:
                            out_frame = draw_mesh(out_frame, res.landmarks, mode=mode)

                elif feature == 'quality':
                    for face in faces:
                        res = task_model.predict(frame, face.landmarks)
                        draw_quality_score(out_frame, face.bbox, res.score)

                elif feature == 'parse':
                    for face in faces:
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        crop = frame[y1:y2, x1:x2]
                        mask = task_model.parse(crop)
                        out_frame[y1:y2, x1:x2] = vis_parsing_maps(crop, mask)

                elif feature == 'segment':
                    combined = np.zeros(frame.shape[:2], dtype=np.float32)
                    for face in faces:
                        mask = task_model.parse(frame, landmarks=face.landmarks).astype(np.float32)
                        if mask.max() > 1.0:
                            mask = mask / 255.0
                        combined = np.maximum(combined, mask)
                    tint = np.zeros_like(out_frame)
                    tint[:, :] = (248, 189, 56)
                    alpha = (combined[..., None] * 0.5).astype(np.float32)
                    out_frame = (out_frame.astype(np.float32) * (1.0 - alpha) + tint.astype(np.float32) * alpha).astype(
                        np.uint8
                    )

                elif feature == 'headpose':
                    for face in faces:
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        res = task_model.estimate(frame[y1:y2, x1:x2])
                        draw_head_pose(out_frame, face.bbox, res.pitch, res.yaw, res.roll, draw_type=draw_type)

                elif feature == 'gaze':
                    for face in faces:
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        res = task_model.estimate(frame[y1:y2, x1:x2])
                        draw_gaze(out_frame, face.bbox, res.pitch, res.yaw)

                elif feature == 'demographics':
                    draw_detections(image=out_frame, faces=faces, draw_score=False)
                    for face in faces:
                        res = task_model.predict(frame, face)
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        parts = [res.sex]
                        if res.age is not None:
                            parts.append(f'{res.age}y')
                        if res.age_group is not None:
                            parts.append(res.age_group)
                        if res.race is not None:
                            parts.append(res.race)
                        draw_text_label(out_frame, ' | '.join(parts), x1, max(24, y1 - 6), (175, 64, 30))

                elif feature == 'emotion':
                    draw_detections(image=out_frame, faces=faces, draw_score=False)
                    for face in faces:
                        res = task_model.predict(frame, face)
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        draw_text_label(
                            out_frame, f'{res.emotion} ({res.confidence:.2f})', x1, max(24, y1 - 6), (237, 58, 124)
                        )

                elif feature == 'facestate':
                    draw_detections(image=out_frame, faces=faces, draw_score=False)
                    for face in faces:
                        res = task_model.predict(frame, face)
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        labels = res.labels(threshold=0.5)
                        draw_text_label(out_frame, ', '.join(labels) or 'none', x1, max(24, y1 - 6), (110, 118, 15))

                elif feature == 'spoofing':
                    for face in faces:
                        res = task_model.predict(frame, face.bbox)
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        color = (94, 197, 34) if res.is_real else (68, 68, 239)
                        cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
                        label = f'{"REAL" if res.is_real else "FAKE"} ({res.confidence:.2f})'
                        draw_text_label(out_frame, label, x1, max(24, y1 - 6), color)

                elif feature == 'verify':
                    for face in faces:
                        emb = recognizer.get_normalized_embedding(frame, face.landmarks)
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        if ref_embedding is None:
                            ref_embedding = emb
                            crop = frame[y1:y2, x1:x2]
                            if crop.size > 0:
                                ref_thumb = cv2.resize(crop, (88, 88))
                        sim = float(compute_similarity(ref_embedding, emb))
                        matched = sim >= threshold
                        color = (94, 197, 34) if matched else (68, 68, 239)
                        cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
                        tag = f'{"MATCH" if matched else "DIFF"} {sim:.2f}'
                        draw_text_label(out_frame, tag, x1, max(24, y1 - 6), color)
                    if ref_thumb is not None and height > 110 and width > 110:
                        out_frame[10:98, 10:98] = ref_thumb
                        cv2.rectangle(out_frame, (10, 10), (98, 98), (248, 189, 56), 2)
                        draw_text_label(out_frame, 'REF', 10, 116, (180, 100, 20), font_scale=0.45)

                elif feature == 'vector_store':
                    assert faiss_store is not None
                    for face in faces:
                        emb = np.asarray(
                            recognizer.get_normalized_embedding(frame, face.landmarks), dtype=np.float32
                        ).reshape(-1)
                        match, sim = faiss_store.search(emb, threshold=threshold)
                        if match is None:
                            pid = len(enrolled_people) + 1
                            meta = {'id': pid, 'label': f'Person #{pid}'}
                            faiss_store.add(emb, meta)
                            enrolled_people.append(meta)
                            label = f'{meta["label"]} (new)'
                            color = (248, 189, 56)
                        else:
                            label = f'{match["label"]} ({sim:.2f})'
                            color = (94, 197, 34)
                        x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                        cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
                        draw_text_label(out_frame, label, x1, max(24, y1 - 6), color)

                elif feature == 'track':
                    assert tracker is not None
                    dets = np.array([[*f.bbox, f.confidence] for f in faces]) if faces else np.empty((0, 5))
                    tracks = tracker.update(dets)
                    tracked_faces = _assign_track_ids(faces, tracks)
                    for tf in tracked_faces:
                        if tf.track_id is not None:
                            unique_tracks.add(int(tf.track_id))
                    draw_tracks(image=out_frame, faces=tracked_faces)

                elif feature == 'anonymize':
                    assert blurrer is not None
                    out_frame = blurrer.anonymize(frame, faces)

            assert proc.stdin is not None
            proc.stdin.write(out_frame.tobytes())
    finally:
        cap.release()
        if proc.stdin is not None:
            proc.stdin.close()
        rc = proc.wait()
        err_fh.close()
        stderr_out = tmp_err.read_text(encoding='utf-8', errors='replace') if tmp_err.exists() else ''
        if tmp_err.exists():
            tmp_err.unlink()
        if rc != 0:
            if tmp_mp4.exists():
                tmp_mp4.unlink()
            raise RuntimeError(f'ffmpeg encoding failed (rc={rc}): {stderr_out[-400:]}')

    os.replace(tmp_mp4, out_mp4)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    if feature == 'track':
        sample_stats['unique_track_ids'] = sorted(unique_tracks)
    elif feature == 'vector_store':
        sample_stats['enrolled_identities'] = len(enrolled_people)
        sample_stats['identities'] = [p['label'] for p in enrolled_people]

    result = {
        'video_id': video_id,
        'feature': feature,
        'options': opts,
        'start_sec': clip_info['start_sec'],
        'duration_sec': clip_info['duration_sec'],
        'width': width,
        'height': height,
        'fps': round(fps, 2),
        'frames_processed': frames_processed,
        'total_face_detections': total_faces,
        'original_url': clip_info['original_url'],
        'processed_url': f'/media/processed/{key}.mp4',
        'processing_sec': elapsed_sec,
        'processing_fps': round(frames_processed / max(0.001, elapsed_sec), 2),
        'cached': False,
        **sample_stats,
    }
    out_json.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


class LiveFeatureProcessor:
    """Stateful per-frame GPU processor for live Webcam and RTSP streams.

    Supports hot-swapping features/options mid-stream and resetting state
    (Verify reference face, FAISS enrolled identities, BYTETracker IDs).
    """

    def __init__(self, service: Any, feature: str = 'detect', options: dict[str, Any] | None = None) -> None:
        self.service = service
        self.feature = 'detect'
        self.options: dict[str, Any] = {}
        self._detector: Any = None
        self._task_model: Any = None
        self._recognizer: Any = None
        self._tracker: BYTETracker | None = None
        self._blurrer: BlurFace | None = None
        self._faiss_store: FAISS | None = None
        self._enrolled_people: list[dict[str, Any]] = []
        self._ref_embedding: np.ndarray | None = None
        self._ref_thumb: np.ndarray | None = None
        self._unique_tracks: set[int] = set()
        self.configure(feature, options or {})

    def configure(self, feature: str, options: dict[str, Any] | None = None) -> None:
        """Hot-swap the active feature and options without restarting the stream."""
        feat = feature.strip().lower()
        opts = dict(options or {})
        self.feature = feat
        self.options = opts

        self._detector = self.service.get_detector(opts.get('model') if feat == 'detect' else None)
        self._task_model = None
        self._recognizer = None
        self._blurrer = None

        if feat == 'detect':
            pass
        elif feat == 'landmarks':
            self._task_model = self.service.get_model(str(opts.get('model', 'landmark106')).lower())
        elif feat == 'facemesh':
            self._task_model = self.service.get_model('facemesh')
        elif feat == 'quality':
            self._task_model = self.service.get_model('quality')
        elif feat == 'parse':
            self._task_model = self.service.get_model('bisenet')
        elif feat == 'segment':
            self._task_model = self.service.get_model('xseg')
        elif feat == 'matting':
            self._task_model = self.service.get_model(str(opts.get('model', 'modnet')).lower())
        elif feat == 'headpose':
            self._task_model = self.service.get_model('headpose')
        elif feat == 'gaze':
            self._task_model = self.service.get_model('gaze')
        elif feat == 'demographics':
            self._task_model = self.service.get_model(str(opts.get('model', 'fairface')).lower())
        elif feat == 'emotion':
            self._task_model = self.service.get_model('emotion')
        elif feat == 'facestate':
            self._task_model = self.service.get_model('face_state')
        elif feat == 'spoofing':
            self._task_model = self.service.get_model('spoofing')
        elif feat == 'verify':
            self._recognizer = self.service.get_recognizer(opts.get('model'))
        elif feat == 'vector_store':
            self._recognizer = self.service.get_recognizer(opts.get('model'))
            if self._faiss_store is None:
                self._faiss_store = FAISS(embedding_size=512, db_path=str(PROCESSED_DIR / '.live_idx'))
        elif feat == 'track':
            if self._tracker is None:
                self._tracker = BYTETracker()
        elif feat == 'anonymize':
            self._blurrer = BlurFace(method=str(opts.get('method', 'pixelate')).lower())
        else:
            raise ValueError(f'Unsupported live feature: {feat!r}')

    def reset_state(self) -> None:
        """Reset stateful task memory (Verify reference, FAISS identities, BYTETracker)."""
        self._ref_embedding = None
        self._ref_thumb = None
        self._enrolled_people.clear()
        self._unique_tracks.clear()
        self._tracker = BYTETracker() if self.feature == 'track' else None
        self._faiss_store = (
            FAISS(embedding_size=512, db_path=str(PROCESSED_DIR / '.live_idx'))
            if self.feature == 'vector_store'
            else None
        )

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Process a single BGR frame on GPU and return (annotated_bgr, stats)."""
        t0 = time.perf_counter()
        out_frame = frame.copy()
        height, width = frame.shape[:2]
        feat = self.feature
        opts = self.options
        threshold = float(opts.get('threshold', 0.4))
        mode = str(opts.get('mode', 'partial'))
        draw_type = str(opts.get('draw_type', 'cube'))
        extra: dict[str, Any] = {}
        face_count = 0

        if feat == 'matting':
            matte = self._task_model.predict(frame).astype(np.float32)
            if matte.ndim == 3:
                matte = matte.squeeze()
            if matte.max() > 1.0:
                matte = matte / 255.0
            matte = np.clip(matte, 0.0, 1.0)[..., None]
            bg = np.full_like(frame, (32, 23, 15))
            out_frame = (frame.astype(np.float32) * matte + bg.astype(np.float32) * (1.0 - matte)).astype(np.uint8)
            extra['foreground_ratio'] = round(float(matte.mean()), 4)
        else:
            faces = self._detector.detect(frame)
            face_count = len(faces)

            if feat == 'detect':
                draw_detections(image=out_frame, faces=faces, draw_score=True)
            elif feat == 'landmarks':
                for face in faces:
                    pts = self._task_model.get_landmarks(frame, face.bbox)
                    for x, y in pts:
                        cv2.circle(out_frame, (int(round(float(x))), int(round(float(y)))), 2, (56, 189, 248), -1)
            elif feat == 'facemesh':
                if faces:
                    for res in self._task_model.predict(frame, faces):
                        out_frame = draw_mesh(out_frame, res.landmarks, mode=mode)
            elif feat == 'quality':
                scores = []
                for face in faces:
                    res = self._task_model.predict(frame, face.landmarks)
                    draw_quality_score(out_frame, face.bbox, res.score)
                    scores.append(round(float(res.score), 3))
                extra['quality_scores'] = scores
            elif feat == 'parse':
                for face in faces:
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    crop = frame[y1:y2, x1:x2]
                    mask = self._task_model.parse(crop)
                    out_frame[y1:y2, x1:x2] = vis_parsing_maps(crop, mask)
            elif feat == 'segment':
                combined = np.zeros(frame.shape[:2], dtype=np.float32)
                for face in faces:
                    mask = self._task_model.parse(frame, landmarks=face.landmarks).astype(np.float32)
                    if mask.max() > 1.0:
                        mask = mask / 255.0
                    combined = np.maximum(combined, mask)
                tint = np.zeros_like(out_frame)
                tint[:, :] = (248, 189, 56)
                alpha = (combined[..., None] * 0.5).astype(np.float32)
                out_frame = (out_frame.astype(np.float32) * (1.0 - alpha) + tint.astype(np.float32) * alpha).astype(
                    np.uint8
                )
            elif feat == 'headpose':
                for face in faces:
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    res = self._task_model.estimate(frame[y1:y2, x1:x2])
                    draw_head_pose(out_frame, face.bbox, res.pitch, res.yaw, res.roll, draw_type=draw_type)
            elif feat == 'gaze':
                for face in faces:
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    res = self._task_model.estimate(frame[y1:y2, x1:x2])
                    draw_gaze(out_frame, face.bbox, res.pitch, res.yaw)
            elif feat == 'demographics':
                draw_detections(image=out_frame, faces=faces, draw_score=False)
                for face in faces:
                    res = self._task_model.predict(frame, face)
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    parts = [res.sex]
                    if res.age is not None:
                        parts.append(f'{res.age}y')
                    if res.age_group is not None:
                        parts.append(res.age_group)
                    if res.race is not None:
                        parts.append(res.race)
                    draw_text_label(out_frame, ' | '.join(parts), x1, max(24, y1 - 6), (175, 64, 30))
            elif feat == 'emotion':
                draw_detections(image=out_frame, faces=faces, draw_score=False)
                for face in faces:
                    res = self._task_model.predict(frame, face)
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    draw_text_label(
                        out_frame, f'{res.emotion} ({res.confidence:.2f})', x1, max(24, y1 - 6), (237, 58, 124)
                    )
            elif feat == 'facestate':
                draw_detections(image=out_frame, faces=faces, draw_score=False)
                for face in faces:
                    res = self._task_model.predict(frame, face)
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    labels = res.labels(threshold=0.5)
                    draw_text_label(out_frame, ', '.join(labels) or 'none', x1, max(24, y1 - 6), (110, 118, 15))
            elif feat == 'spoofing':
                for face in faces:
                    res = self._task_model.predict(frame, face.bbox)
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    color = (94, 197, 34) if res.is_real else (68, 68, 239)
                    cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
                    draw_text_label(
                        out_frame,
                        f'{"REAL" if res.is_real else "FAKE"} ({res.confidence:.2f})',
                        x1,
                        max(24, y1 - 6),
                        color,
                    )
            elif feat == 'verify':
                for face in faces:
                    emb = self._recognizer.get_normalized_embedding(frame, face.landmarks)
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    if self._ref_embedding is None:
                        self._ref_embedding = emb
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0:
                            self._ref_thumb = cv2.resize(crop, (88, 88))
                    sim = float(compute_similarity(self._ref_embedding, emb))
                    matched = sim >= threshold
                    color = (94, 197, 34) if matched else (68, 68, 239)
                    cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
                    draw_text_label(
                        out_frame, f'{"MATCH" if matched else "DIFF"} {sim:.2f}', x1, max(24, y1 - 6), color
                    )
                if self._ref_thumb is not None and height > 110 and width > 110:
                    out_frame[10:98, 10:98] = self._ref_thumb
                    cv2.rectangle(out_frame, (10, 10), (98, 98), (248, 189, 56), 2)
                    draw_text_label(out_frame, 'REF', 10, 116, (180, 100, 20), font_scale=0.45)
                extra['has_reference'] = self._ref_embedding is not None
            elif feat == 'vector_store':
                if self._faiss_store is None:
                    self._faiss_store = FAISS(embedding_size=512, db_path=str(PROCESSED_DIR / '.live_idx'))
                for face in faces:
                    emb = np.asarray(
                        self._recognizer.get_normalized_embedding(frame, face.landmarks), dtype=np.float32
                    ).reshape(-1)
                    match, sim = self._faiss_store.search(emb, threshold=threshold)
                    if match is None:
                        pid = len(self._enrolled_people) + 1
                        meta = {'id': pid, 'label': f'Person #{pid}'}
                        self._faiss_store.add(emb, meta)
                        self._enrolled_people.append(meta)
                        label = f'{meta["label"]} (new)'
                        color = (248, 189, 56)
                    else:
                        label = f'{match["label"]} ({sim:.2f})'
                        color = (94, 197, 34)
                    x1, y1, x2, y2 = _clip_box(face.bbox, frame.shape)
                    cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
                    draw_text_label(out_frame, label, x1, max(24, y1 - 6), color)
                extra['enrolled_identities'] = len(self._enrolled_people)
            elif feat == 'track':
                if self._tracker is None:
                    self._tracker = BYTETracker()
                dets = np.array([[*f.bbox, f.confidence] for f in faces]) if faces else np.empty((0, 5))
                tracks = self._tracker.update(dets)
                tracked_faces = _assign_track_ids(faces, tracks)
                for tf in tracked_faces:
                    if tf.track_id is not None:
                        self._unique_tracks.add(int(tf.track_id))
                draw_tracks(image=out_frame, faces=tracked_faces)
                extra['unique_tracks'] = len(self._unique_tracks)
            elif feat == 'anonymize':
                assert self._blurrer is not None
                out_frame = self._blurrer.anonymize(frame, faces)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return out_frame, {
            'feature': feat,
            'faces': face_count,
            'width': width,
            'height': height,
            'elapsed_ms': elapsed_ms,
            **extra,
        }
