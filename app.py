"""UniFace FastAPI server covering all 15 README tasks with GPU-only execution."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel

from video_pipeline import (
    DEFAULT_CLIP_DURATION,
    DEFAULT_CLIP_START,
    DEFAULT_YOUTUBE_URL,
    MEDIA_ROOT,
    LiveFeatureProcessor,
    download_youtube_video,
    ensure_clip,
    extract_youtube_id,
    list_downloaded_videos,
    process_video_feature,
)

from uniface import (
    FAISS,
    SCRFD,
    AdaFace,
    AgeGender,
    ArcFace,
    AuraFace,
    BiSeNet,
    BlazeFace,
    BlurFace,
    BYTETracker,
    CenterFace,
    EdgeFace,
    EDifFIQA,
    Emotion,
    Face,
    FaceAnalyzer,
    FaceAttribNet,
    FaceMesh,
    FairFace,
    HeadPose,
    HyperFace,
    Landmark106,
    MiniFASNet,
    MobileFace,
    MobileGaze,
    MODNet,
    PIPNet,
    PPMatting,
    RetinaFace,
    SphereFace,
    XSeg,
    YOLOv5Face,
    YOLOv8Face,
    __version__,
    compute_similarity,
)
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

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent
WEB_INDEX_PATH = REPO_ROOT / 'web' / 'index.html'

DETECTOR_NAME = os.getenv('UNIFACE_DETECTOR', 'retinaface').strip().lower()
RECOGNIZER_NAME = os.getenv('UNIFACE_RECOGNIZER', 'arcface').strip().lower()
ENABLE_AGE_GENDER = os.getenv('UNIFACE_ENABLE_AGE_GENDER', 'true').strip().lower() in {'1', 'true', 'yes', 'on'}
VERIFY_THRESHOLD = float(os.getenv('UNIFACE_VERIFY_THRESHOLD', '0.4'))
GPU_PROVIDERS = ['CUDAExecutionProvider']

DETECTOR_REGISTRY = {
    'retinaface': RetinaFace,
    'scrfd': SCRFD,
    'centerface': CenterFace,
    'yolov5': YOLOv5Face,
    'yolov8': YOLOv8Face,
    'blazeface': BlazeFace,
}

RECOGNIZER_REGISTRY = {
    'arcface': ArcFace,
    'adaface': AdaFace,
    'edgeface': EdgeFace,
    'mobileface': MobileFace,
    'sphereface': SphereFace,
    'auraface': AuraFace,
    'hyperface': HyperFace,
}

BLUR_METHODS = ('pixelate', 'gaussian', 'blackout', 'elliptical', 'median')


def _clip_box(bbox: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x1 = max(0, min(w - 1, int(round(float(bbox[0])))))
    y1 = max(0, min(h - 1, int(round(float(bbox[1])))))
    x2 = max(x1 + 1, min(w, int(round(float(bbox[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(bbox[3])))))
    return x1, y1, x2, y2


def _bgr_to_data_url(image_bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode('.jpg', image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError('Failed to encode image as JPEG.')
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')
    return f'data:image/jpeg;base64,{b64}'


def _png_to_data_url(image_bgra_or_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode('.png', image_bgra_or_bgr)
    if not ok:
        raise RuntimeError('Failed to encode image as PNG.')
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')
    return f'data:image/png;base64,{b64}'


def _assign_track_ids(faces: list[Face], tracks: np.ndarray) -> list[Face]:
    if len(tracks) == 0 or not faces:
        return []
    tracked: list[Face] = []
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


class UniFaceService:
    """Manages GPU-only UniFace models, lazy task loaders, and vector store."""

    def __init__(self) -> None:
        self.detector_name = DETECTOR_NAME
        self.recognizer_name = RECOGNIZER_NAME
        self.enable_age_gender = ENABLE_AGE_GENDER
        self.analyzer: FaceAnalyzer | None = None
        self._lock = threading.Lock()
        self._detectors: dict[str, Any] = {}
        self._recognizers: dict[str, Any] = {}
        self._models: dict[str, Any] = {}
        self._store: FAISS | None = None
        self._store_entries: list[dict[str, Any]] = []

    def load(self) -> None:
        """Initialize core detector, recognizer, and optional AgeGender on GPU only."""
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls(cuda=True, cudnn=True)

        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError(
                'CUDAExecutionProvider is not available in onnxruntime. '
                'GPU execution is required and CPU fallback is disabled.'
            )

        detector = self.get_detector(self.detector_name)
        recognizer = self.get_recognizer(self.recognizer_name)
        predictors = [self.get_model('age_gender')] if self.enable_age_gender else []

        self.analyzer = FaceAnalyzer(
            detector=detector,
            recognizer=recognizer,
            predictors=predictors,
        )
        self._store = FAISS(embedding_size=512, db_path=str(REPO_ROOT / '.vector_index'))

    @staticmethod
    def _assert_gpu_session(name: str, component: Any) -> None:
        session = getattr(component, 'session', None)
        if session is None:
            raise RuntimeError(f'Component {name!r} has no ONNX Runtime session.')
        active = session.get_providers()
        if not active or active[0] != 'CUDAExecutionProvider':
            raise RuntimeError(
                f'Component {name!r} initialized with providers={active}, '
                'expected CUDAExecutionProvider (CPU fallback is disabled).'
            )

    def get_detector(self, name: str | None = None) -> Any:
        key = (name or self.detector_name).strip().lower()
        if key not in DETECTOR_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail=f'Unsupported detector {key!r}. Choose from: {", ".join(sorted(DETECTOR_REGISTRY))}',
            )
        with self._lock:
            if key not in self._detectors:
                model = DETECTOR_REGISTRY[key](providers=GPU_PROVIDERS)
                self._assert_gpu_session(f'detector:{key}', model)
                self._detectors[key] = model
            return self._detectors[key]

    def get_recognizer(self, name: str | None = None) -> Any:
        key = (name or self.recognizer_name).strip().lower()
        if key not in RECOGNIZER_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail=f'Unsupported recognizer {key!r}. Choose from: {", ".join(sorted(RECOGNIZER_REGISTRY))}',
            )
        with self._lock:
            if key not in self._recognizers:
                model = RECOGNIZER_REGISTRY[key](providers=GPU_PROVIDERS)
                self._assert_gpu_session(f'recognizer:{key}', model)
                self._recognizers[key] = model
            return self._recognizers[key]

    def get_model(self, key: str) -> Any:
        """Lazily load and cache any UniFace task model on GPU only."""
        with self._lock:
            if key in self._models:
                return self._models[key]

            if key == 'age_gender':
                model = AgeGender(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'fairface':
                model = FairFace(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'emotion':
                model = Emotion()
                if getattr(model, 'device', None) is None or model.device.type != 'cuda':
                    raise RuntimeError(
                        f'Emotion initialized on {getattr(model, "device", None)}, '
                        'expected CUDA GPU (CPU fallback is disabled).'
                    )
            elif key == 'face_state':
                model = FaceAttribNet(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'landmark106':
                model = Landmark106(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'pipnet':
                model = PIPNet(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'facemesh':
                model = FaceMesh(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'quality':
                model = EDifFIQA(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'bisenet':
                model = BiSeNet(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'xseg':
                model = XSeg(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'modnet':
                model = MODNet(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'ppmatting':
                model = PPMatting(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'headpose':
                model = HeadPose(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'gaze':
                model = MobileGaze(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            elif key == 'spoofing':
                model = MiniFASNet(providers=GPU_PROVIDERS)
                self._assert_gpu_session(key, model)
            else:
                raise HTTPException(status_code=400, detail=f'Unknown model key: {key!r}')

            self._models[key] = model
            return model

    def get_active_providers(self) -> dict[str, Any]:
        providers: dict[str, Any] = {}
        for k, m in self._detectors.items():
            providers[f'detector:{k}'] = m.session.get_providers()
        for k, m in self._recognizers.items():
            providers[f'recognizer:{k}'] = m.session.get_providers()
        for k, m in self._models.items():
            if getattr(m, 'session', None) is not None:
                providers[k] = m.session.get_providers()
            elif getattr(m, 'device', None) is not None:
                providers[k] = [f'torch:{m.device}']
        return providers

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        include_embedding: bool = False,
        include_annotated: bool = False,
    ) -> dict[str, Any]:
        if self.analyzer is None:
            raise RuntimeError('UniFace service is not initialized.')
        faces = self.analyzer.analyze(image_bgr)
        serialized = [self._serialize_face(face, include_embedding=include_embedding) for face in faces]
        result: dict[str, Any] = {'face_count': len(serialized), 'faces': serialized}
        if include_annotated:
            canvas = image_bgr.copy()
            draw_detections(image=canvas, faces=faces, draw_score=True)
            result['annotated_image'] = _bgr_to_data_url(canvas)
        return result

    def extract_primary_face(
        self,
        image_bgr: np.ndarray,
        recognizer_name: str | None = None,
    ) -> Face:
        detector = self.get_detector(self.detector_name)
        recognizer = self.get_recognizer(recognizer_name)
        faces = detector.detect(image_bgr)
        if not faces:
            raise HTTPException(status_code=422, detail='No face detected in image.')

        def _area(face: Face) -> float:
            x1, y1, x2, y2 = face.bbox
            return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))

        primary = max(faces, key=_area)
        primary.embedding = recognizer.get_normalized_embedding(image_bgr, primary.landmarks)
        return primary

    @staticmethod
    def _serialize_face(face: Face, include_embedding: bool = False) -> dict[str, Any]:
        item: dict[str, Any] = {
            'bbox': [round(float(v), 2) for v in face.bbox.tolist()],
            'confidence': round(float(face.confidence), 4),
            'landmarks': [[round(float(x), 2) for x in pt] for pt in face.landmarks.tolist()],
        }
        if face.age is not None:
            item['age'] = int(face.age)
        if face.age_group is not None:
            item['age_group'] = face.age_group
        if face.gender is not None:
            item['gender'] = int(face.gender)
            item['sex'] = face.sex
        if face.race is not None:
            item['race'] = face.race
        if face.emotion is not None:
            item['emotion'] = face.emotion
        if face.emotion_confidence is not None:
            item['emotion_confidence'] = round(float(face.emotion_confidence), 4)
        if face.track_id is not None:
            item['track_id'] = int(face.track_id)
        if face.embedding is not None:
            emb = np.asarray(face.embedding, dtype=np.float32).reshape(-1)
            item['embedding_dim'] = int(emb.shape[0])
            if include_embedding:
                item['embedding'] = emb.tolist()
        return item

    def store_add(self, label: str, image_bgr: np.ndarray) -> dict[str, Any]:
        if self._store is None:
            raise RuntimeError('Vector store is not initialized.')
        face = self.extract_primary_face(image_bgr)
        emb = np.asarray(face.embedding, dtype=np.float32).reshape(-1)
        entry_id = len(self._store_entries) + 1
        meta = {'id': entry_id, 'label': label}
        with self._lock:
            self._store.add(emb, meta)
            self._store_entries.append(meta)
        return {
            'added': meta,
            'total_entries': len(self._store_entries),
            'face': self._serialize_face(face, include_embedding=False),
        }

    def store_search(self, image_bgr: np.ndarray, threshold: float = 0.4) -> dict[str, Any]:
        if self._store is None:
            raise RuntimeError('Vector store is not initialized.')
        face = self.extract_primary_face(image_bgr)
        emb = np.asarray(face.embedding, dtype=np.float32).reshape(-1)
        with self._lock:
            match, score = self._store.search(emb, threshold=threshold)
        return {
            'matched': match is not None,
            'match': match,
            'similarity': round(float(score), 6),
            'threshold': threshold,
            'total_entries': len(self._store_entries),
            'face': self._serialize_face(face, include_embedding=False),
        }

    def store_list(self) -> dict[str, Any]:
        return {'total_entries': len(self._store_entries), 'entries': list(self._store_entries)}

    def store_clear(self) -> dict[str, Any]:
        with self._lock:
            self._store = FAISS(embedding_size=512, db_path=str(REPO_ROOT / '.vector_index'))
            self._store_entries.clear()
        return {'cleared': True, 'total_entries': 0}


service = UniFaceService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title='UniFace Unified Face Analysis Service',
    description='GPU-accelerated API and UI covering all 15 UniFace tasks',
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
app.mount('/media', StaticFiles(directory=str(MEDIA_ROOT)), name='media')


async def _read_upload_bgr(upload: UploadFile) -> np.ndarray:
    raw = await upload.read()
    if not raw:
        raise HTTPException(status_code=400, detail=f'Empty file: {upload.filename}')
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail=f'Invalid image: {upload.filename}')
    return img


@app.get('/', response_class=HTMLResponse)
async def index() -> str:
    """Serve the unified UniFace demo web UI."""
    if not WEB_INDEX_PATH.exists():
        raise HTTPException(status_code=500, detail='Web UI file not found.')
    return WEB_INDEX_PATH.read_text(encoding='utf-8')


@app.get('/health')
async def health() -> dict[str, Any]:
    """Return service health, GPU status, and loaded models."""
    return {
        'status': 'ok',
        'version': __version__,
        'model_loaded': service.analyzer is not None,
        'gpu_only': True,
        'detector': service.detector_name,
        'recognizer': service.recognizer_name,
        'age_gender_enabled': service.enable_age_gender,
        'default_threshold': VERIFY_THRESHOLD,
        'onnxruntime_version': ort.__version__,
        'onnxruntime_providers': ort.get_available_providers(),
        'active_providers': service.get_active_providers(),
        'available_detectors': sorted(DETECTOR_REGISTRY),
        'available_recognizers': sorted(RECOGNIZER_REGISTRY),
        'available_blur_methods': list(BLUR_METHODS),
    }


# ---------------------------------------------------------------------------
# 1. Face Detection & Unified Analysis
# ---------------------------------------------------------------------------
@app.post('/api/detect')
async def detect(
    file: UploadFile = File(...),
    model: str = Form(DETECTOR_NAME),
    include_annotated: bool = Form(True),
) -> dict[str, Any]:
    """Detect faces using any of the 6 UniFace detection models."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    detector = service.get_detector(model)
    faces = detector.detect(img)
    result: dict[str, Any] = {
        'model': model.lower(),
        'face_count': len(faces),
        'faces': [service._serialize_face(f) for f in faces],
    }
    if include_annotated:
        canvas = img.copy()
        draw_detections(image=canvas, faces=faces, draw_score=True)
        result['annotated_image'] = _bgr_to_data_url(canvas)
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.post('/api/analyze')
@app.post('/analyze')
async def analyze(
    file: UploadFile = File(...),
    include_embedding: bool = Form(False),
    include_annotated: bool = Form(True),
) -> dict[str, Any]:
    """Run unified FaceAnalyzer (detection + embedding + AgeGender)."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    result = service.analyze_image(
        img,
        include_embedding=include_embedding,
        include_annotated=include_annotated,
    )
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    return result


# ---------------------------------------------------------------------------
# 2. Face Recognition (Embed & Verify)
# ---------------------------------------------------------------------------
@app.post('/api/embed')
@app.post('/embed')
async def embed(
    file: UploadFile = File(...),
    model: str = Form(RECOGNIZER_NAME),
) -> dict[str, Any]:
    """Extract a normalized face embedding for the primary detected face."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    face = service.extract_primary_face(img, recognizer_name=model)
    result = service._serialize_face(face, include_embedding=True)
    result['model'] = model.lower()
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.post('/api/verify')
@app.post('/verify')
async def verify(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    model: str = Form(RECOGNIZER_NAME),
    threshold: float = Form(VERIFY_THRESHOLD),
) -> dict[str, Any]:
    """Verify whether two uploaded images belong to the same person."""
    start = time.perf_counter()
    img1 = await _read_upload_bgr(image1)
    img2 = await _read_upload_bgr(image2)
    face1 = service.extract_primary_face(img1, recognizer_name=model)
    face2 = service.extract_primary_face(img2, recognizer_name=model)
    similarity = float(compute_similarity(face1.embedding, face2.embedding))
    return {
        'model': model.lower(),
        'verified': bool(similarity >= threshold),
        'similarity': round(similarity, 6),
        'threshold': threshold,
        'image1': service._serialize_face(face1),
        'image2': service._serialize_face(face2),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 3. Facial Landmarks (106-pt & PIPNet 98-pt)
# ---------------------------------------------------------------------------
@app.post('/api/landmarks')
async def landmarks(
    file: UploadFile = File(...),
    model: str = Form('landmark106'),
) -> dict[str, Any]:
    """Predict dense 2D facial landmarks (2d106det or PIPNet)."""
    start = time.perf_counter()
    key = model.strip().lower()
    if key not in {'landmark106', 'pipnet'}:
        raise HTTPException(status_code=400, detail='Choose model: landmark106 or pipnet')
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    lm_model = service.get_model(key)
    canvas = img.copy()
    items = []
    for face in faces:
        pts = lm_model.get_landmarks(img, face.bbox)
        for x, y in pts:
            cv2.circle(canvas, (int(round(float(x))), int(round(float(y)))), 2, (56, 189, 248), -1)
        items.append({'bbox': [round(float(v), 2) for v in face.bbox.tolist()], 'num_points': int(len(pts))})
    return {
        'model': key,
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 4. Face Mesh (468-pt 3D)
# ---------------------------------------------------------------------------
@app.post('/api/facemesh')
async def facemesh(
    file: UploadFile = File(...),
    mode: str = Form('partial'),
) -> dict[str, Any]:
    """Predict 468-point 3D Face Mesh."""
    start = time.perf_counter()
    if mode not in {'partial', 'full', 'points'}:
        raise HTTPException(status_code=400, detail='mode must be partial, full, or points')
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    mesh_model = service.get_model('facemesh')
    results = mesh_model.predict(img, faces) if faces else []
    canvas = img.copy()
    items = []
    for face, res in zip(faces, results, strict=False):
        canvas = draw_mesh(canvas, res.landmarks, mode=mode)
        items.append(
            {
                'bbox': [round(float(v), 2) for v in face.bbox.tolist()],
                'num_points': int(res.landmarks.shape[0]),
                'score': round(float(res.score), 4),
            }
        )
    return {
        'mode': mode,
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 5. Face Quality (eDifFIQA)
# ---------------------------------------------------------------------------
@app.post('/api/quality')
async def quality(file: UploadFile = File(...)) -> dict[str, Any]:
    """Estimate face image quality score in [0, 1] using eDifFIQA."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    q_model = service.get_model('quality')
    canvas = img.copy()
    items = []
    for face in faces:
        res = q_model.predict(img, face.landmarks)
        draw_quality_score(canvas, face.bbox, res.score)
        items.append(
            {
                'bbox': [round(float(v), 2) for v in face.bbox.tolist()],
                'quality_score': round(float(res.score), 4),
            }
        )
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 6. Face Parsing (BiSeNet 19-class)
# ---------------------------------------------------------------------------
@app.post('/api/parse')
async def parse_face(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run 19-class semantic face parsing with BiSeNet."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    parser = service.get_model('bisenet')
    canvas = img.copy()
    items = []
    for face in faces:
        x1, y1, x2, y2 = _clip_box(face.bbox, img.shape)
        crop = img[y1:y2, x1:x2]
        mask = parser.parse(crop)
        vis = vis_parsing_maps(crop, mask)
        canvas[y1:y2, x1:x2] = vis
        classes_present = sorted(int(c) for c in np.unique(mask))
        items.append({'bbox': [x1, y1, x2, y2], 'classes_present': classes_present})
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 7. Face Segmentation (XSeg)
# ---------------------------------------------------------------------------
@app.post('/api/segment')
async def segment_face(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run XSeg occlusion-aware face segmentation."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    xseg = service.get_model('xseg')
    canvas = img.copy()
    combined_mask = np.zeros(img.shape[:2], dtype=np.float32)
    items = []
    for face in faces:
        mask = xseg.parse(img, landmarks=face.landmarks).astype(np.float32)
        if mask.max() > 1.0:
            mask = mask / 255.0
        combined_mask = np.maximum(combined_mask, mask)
        items.append(
            {
                'bbox': [round(float(v), 2) for v in face.bbox.tolist()],
                'mask_coverage': round(float(mask.mean()), 4),
            }
        )
    overlay = canvas.copy()
    tint = np.zeros_like(canvas)
    tint[:, :] = (248, 189, 56)  # cyan-blue in BGR
    alpha = (combined_mask[..., None] * 0.5).astype(np.float32)
    blended = (overlay.astype(np.float32) * (1.0 - alpha) + tint.astype(np.float32) * alpha).astype(np.uint8)
    mask_u8 = np.clip(combined_mask * 255.0, 0, 255).astype(np.uint8)
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(blended),
        'mask_image': _png_to_data_url(mask_u8),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 8. Portrait Matting (MODNet / PP-Matting)
# ---------------------------------------------------------------------------
@app.post('/api/matting')
async def matting(
    file: UploadFile = File(...),
    model: str = Form('modnet'),
) -> dict[str, Any]:
    """Run trimap-free portrait matting (MODNet or PP-Matting)."""
    start = time.perf_counter()
    key = model.strip().lower()
    if key not in {'modnet', 'ppmatting'}:
        raise HTTPException(status_code=400, detail='Choose model: modnet or ppmatting')
    img = await _read_upload_bgr(file)
    mat_model = service.get_model(key)
    matte = mat_model.predict(img).astype(np.float32)
    if matte.ndim == 3:
        matte = matte.squeeze()
    if matte.max() > 1.0:
        matte = matte / 255.0
    matte = np.clip(matte, 0.0, 1.0)
    alpha_u8 = (matte * 255.0).astype(np.uint8)
    bgra = np.dstack([img, alpha_u8])
    return {
        'model': key,
        'foreground_ratio': round(float(matte.mean()), 4),
        'cutout_image': _png_to_data_url(bgra),
        'matte_image': _png_to_data_url(alpha_u8),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 9. Head Pose Estimation
# ---------------------------------------------------------------------------
@app.post('/api/headpose')
async def headpose(
    file: UploadFile = File(...),
    draw_type: str = Form('cube'),
) -> dict[str, Any]:
    """Estimate 3D head pose (pitch, yaw, roll in degrees)."""
    start = time.perf_counter()
    if draw_type not in {'cube', 'axis'}:
        raise HTTPException(status_code=400, detail='draw_type must be cube or axis')
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    hp_model = service.get_model('headpose')
    canvas = img.copy()
    items = []
    for face in faces:
        x1, y1, x2, y2 = _clip_box(face.bbox, img.shape)
        res = hp_model.estimate(img[y1:y2, x1:x2])
        draw_head_pose(canvas, face.bbox, res.pitch, res.yaw, res.roll, draw_type=draw_type)
        items.append(
            {
                'bbox': [x1, y1, x2, y2],
                'pitch_deg': round(float(res.pitch), 2),
                'yaw_deg': round(float(res.yaw), 2),
                'roll_deg': round(float(res.roll), 2),
            }
        )
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 10. Gaze Estimation
# ---------------------------------------------------------------------------
@app.post('/api/gaze')
async def gaze(file: UploadFile = File(...)) -> dict[str, Any]:
    """Estimate 3D gaze direction (pitch, yaw) with MobileGaze."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    gaze_model = service.get_model('gaze')
    canvas = img.copy()
    items = []
    for face in faces:
        x1, y1, x2, y2 = _clip_box(face.bbox, img.shape)
        res = gaze_model.estimate(img[y1:y2, x1:x2])
        draw_gaze(canvas, face.bbox, res.pitch, res.yaw)
        items.append(
            {
                'bbox': [x1, y1, x2, y2],
                'pitch_rad': round(float(res.pitch), 4),
                'yaw_rad': round(float(res.yaw), 4),
                'pitch_deg': round(math.degrees(float(res.pitch)), 2),
                'yaw_deg': round(math.degrees(float(res.yaw)), 2),
            }
        )
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 11. Demographics (AgeGender & FairFace)
# ---------------------------------------------------------------------------
@app.post('/api/demographics')
async def demographics(
    file: UploadFile = File(...),
    model: str = Form('fairface'),
) -> dict[str, Any]:
    """Predict demographics with AgeGender (age, sex) or FairFace (age_group, sex, race)."""
    start = time.perf_counter()
    key = model.strip().lower()
    if key not in {'age_gender', 'fairface'}:
        raise HTTPException(status_code=400, detail='Choose model: age_gender or fairface')
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    demo_model = service.get_model(key)
    canvas = img.copy()
    draw_detections(image=canvas, faces=faces, draw_score=False)
    items = []
    for face in faces:
        res = demo_model.predict(img, face)
        x1, y1, x2, y2 = _clip_box(face.bbox, img.shape)
        parts = [res.sex]
        if res.age is not None:
            parts.append(f'{res.age}y')
        if res.age_group is not None:
            parts.append(res.age_group)
        if res.race is not None:
            parts.append(res.race)
        draw_text_label(canvas, ' | '.join(parts), x1, max(24, y1 - 6), (30, 64, 175))
        items.append(
            {
                'bbox': [x1, y1, x2, y2],
                'sex': res.sex,
                'age': res.age,
                'age_group': res.age_group,
                'race': res.race,
            }
        )
    return {
        'model': key,
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 12. Emotion Recognition (AffectNet)
# ---------------------------------------------------------------------------
@app.post('/api/emotion')
async def emotion(file: UploadFile = File(...)) -> dict[str, Any]:
    """Predict facial emotion using AffectNet on GPU."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    emo_model = service.get_model('emotion')
    canvas = img.copy()
    draw_detections(image=canvas, faces=faces, draw_score=False)
    items = []
    for face in faces:
        res = emo_model.predict(img, face)
        x1, y1, x2, y2 = _clip_box(face.bbox, img.shape)
        draw_text_label(canvas, f'{res.emotion} ({res.confidence:.2f})', x1, max(24, y1 - 6), (124, 58, 237))
        items.append(
            {
                'bbox': [x1, y1, x2, y2],
                'emotion': res.emotion,
                'confidence': round(float(res.confidence), 4),
            }
        )
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 13. Face States (FaceAttribNet)
# ---------------------------------------------------------------------------
@app.post('/api/facestate')
async def facestate(file: UploadFile = File(...)) -> dict[str, Any]:
    """Predict face states (eyes open, glasses, sunglasses, mask) with FaceAttribNet."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    state_model = service.get_model('face_state')
    canvas = img.copy()
    draw_detections(image=canvas, faces=faces, draw_score=False)
    items = []
    for face in faces:
        res = state_model.predict(img, face)
        x1, y1, x2, y2 = _clip_box(face.bbox, img.shape)
        labels = res.labels(threshold=0.5)
        draw_text_label(canvas, ', '.join(labels) or 'none', x1, max(24, y1 - 6), (15, 118, 110))
        items.append(
            {
                'bbox': [x1, y1, x2, y2],
                'probabilities': {k: round(float(v), 4) for k, v in res.as_dict().items()},
                'active_labels': labels,
            }
        )
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 14. Anti-Spoofing (MiniFASNet)
# ---------------------------------------------------------------------------
@app.post('/api/spoofing')
async def spoofing(file: UploadFile = File(...)) -> dict[str, Any]:
    """Detect real vs spoofed/replayed faces using MiniFASNet."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    spoof_model = service.get_model('spoofing')
    canvas = img.copy()
    items = []
    for face in faces:
        res = spoof_model.predict(img, face.bbox)
        x1, y1, x2, y2 = _clip_box(face.bbox, img.shape)
        color = (34, 197, 94) if res.is_real else (68, 68, 239)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f'{"REAL" if res.is_real else "FAKE"} ({res.confidence:.2f})'
        draw_text_label(canvas, label, x1, max(24, y1 - 6), color)
        items.append(
            {
                'bbox': [x1, y1, x2, y2],
                'is_real': bool(res.is_real),
                'label': 'Real' if res.is_real else 'Fake',
                'confidence': round(float(res.confidence), 4),
            }
        )
    return {
        'face_count': len(items),
        'faces': items,
        'annotated_image': _bgr_to_data_url(canvas),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 15. Face Anonymization (BlurFace - 5 methods)
# ---------------------------------------------------------------------------
@app.post('/api/anonymize')
async def anonymize(
    file: UploadFile = File(...),
    method: str = Form('pixelate'),
) -> dict[str, Any]:
    """Anonymize detected faces using one of 5 BlurFace methods."""
    start = time.perf_counter()
    method_key = method.strip().lower()
    if method_key not in BLUR_METHODS:
        raise HTTPException(
            status_code=400,
            detail=f'Unsupported method {method_key!r}. Choose from: {", ".join(BLUR_METHODS)}',
        )
    img = await _read_upload_bgr(file)
    faces = service.get_detector().detect(img)
    blurrer = BlurFace(method=method_key)
    anonymized = blurrer.anonymize(img, faces)
    return {
        'method': method_key,
        'face_count': len(faces),
        'annotated_image': _bgr_to_data_url(anonymized),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 16. Face Tracking (BYTETracker across uploaded frames)
# ---------------------------------------------------------------------------
@app.post('/api/track')
async def track(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Track faces with persistent IDs across an ordered sequence of image frames."""
    start = time.perf_counter()
    if not files:
        raise HTTPException(status_code=400, detail='Upload at least one image frame.')
    detector = service.get_detector()
    tracker = BYTETracker()
    frame_results = []
    for frame_idx, upload in enumerate(files, start=1):
        img = await _read_upload_bgr(upload)
        faces = detector.detect(img)
        dets = np.array([[*f.bbox, f.confidence] for f in faces]) if faces else np.empty((0, 5))
        tracks = tracker.update(dets)
        tracked_faces = _assign_track_ids(faces, tracks)
        canvas = img.copy()
        draw_tracks(image=canvas, faces=tracked_faces)
        frame_results.append(
            {
                'frame': frame_idx,
                'filename': upload.filename,
                'track_count': len(tracked_faces),
                'tracks': [
                    {
                        'track_id': int(f.track_id) if f.track_id is not None else None,
                        'bbox': [round(float(v), 2) for v in f.bbox.tolist()],
                        'confidence': round(float(f.confidence), 4),
                    }
                    for f in tracked_faces
                ],
                'annotated_image': _bgr_to_data_url(canvas),
            }
        )
    return {
        'frame_count': len(frame_results),
        'frames': frame_results,
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 17. Vector Store (FAISS Enrollment & Search)
# ---------------------------------------------------------------------------
@app.post('/api/store/add')
async def store_add(
    label: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Enroll a labeled face into the FAISS vector store."""
    start = time.perf_counter()
    clean_label = label.strip()
    if not clean_label:
        raise HTTPException(status_code=400, detail='Label cannot be empty.')
    img = await _read_upload_bgr(file)
    result = service.store_add(clean_label, img)
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.post('/api/store/search')
async def store_search(
    file: UploadFile = File(...),
    threshold: float = Form(VERIFY_THRESHOLD),
) -> dict[str, Any]:
    """Search the FAISS vector store for the closest matching enrolled identity."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    result = service.store_search(img, threshold=threshold)
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.get('/api/store/list')
async def store_list() -> dict[str, Any]:
    """List all enrolled identities in the FAISS vector store."""
    return service.store_list()


@app.delete('/api/store/clear')
async def store_clear() -> dict[str, Any]:
    """Clear all entries from the FAISS vector store."""
    return service.store_clear()


# ---------------------------------------------------------------------------
# 18. YouTube Video Download, Clip & GPU Feature Processing
# ---------------------------------------------------------------------------
class VideoDownloadRequest(BaseModel):
    url: str


class VideoClipRequest(BaseModel):
    video_id: str
    start_sec: float = DEFAULT_CLIP_START
    duration_sec: float = DEFAULT_CLIP_DURATION


class VideoProcessRequest(BaseModel):
    video_id: str
    feature: str
    start_sec: float = DEFAULT_CLIP_START
    duration_sec: float = DEFAULT_CLIP_DURATION
    model: str | None = None
    mode: str | None = None
    draw_type: str | None = None
    method: str | None = None
    threshold: float | None = None
    force: bool = False


@app.get('/api/video/list')
async def video_list() -> dict[str, Any]:
    """List cached YouTube videos and default clip configuration."""
    return {
        'default_url': DEFAULT_YOUTUBE_URL,
        'default_video_id': extract_youtube_id(DEFAULT_YOUTUBE_URL),
        'default_clip_start': DEFAULT_CLIP_START,
        'default_clip_duration': DEFAULT_CLIP_DURATION,
        'videos': list_downloaded_videos(),
    }


@app.post('/api/video/download')
def video_download(req: VideoDownloadRequest) -> dict[str, Any]:
    """Download a YouTube video (or reuse cached copy) and prepare its default clip."""
    try:
        meta = download_youtube_video(req.url)
        clip = ensure_clip(meta['video_id'], start_sec=DEFAULT_CLIP_START, duration_sec=DEFAULT_CLIP_DURATION)
        return {
            **meta,
            'original_clip_url': clip['original_url'],
            'clip_start': clip['start_sec'],
            'clip_duration': clip['duration_sec'],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f'Video download failed: {exc}') from exc


@app.post('/api/video/clip')
def video_clip(req: VideoClipRequest) -> dict[str, Any]:
    """Trim or return cached H.264 original clip for a downloaded video."""
    try:
        clip = ensure_clip(req.video_id, start_sec=req.start_sec, duration_sec=req.duration_sec)
        return {
            'video_id': req.video_id,
            'original_url': clip['original_url'],
            'start_sec': clip['start_sec'],
            'duration_sec': clip['duration_sec'],
            'width': clip['width'],
            'height': clip['height'],
            'fps': clip['fps'],
            'duration': clip['duration'],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f'Clip extraction failed: {exc}') from exc


@app.post('/api/video/process')
def video_process(req: VideoProcessRequest) -> dict[str, Any]:
    """Process a cached clip through any of the 15 UniFace features on GPU."""
    options: dict[str, Any] = {}
    if req.model is not None:
        options['model'] = req.model
    if req.mode is not None:
        options['mode'] = req.mode
    if req.draw_type is not None:
        options['draw_type'] = req.draw_type
    if req.method is not None:
        options['method'] = req.method
    if req.threshold is not None:
        options['threshold'] = req.threshold
    try:
        return process_video_feature(
            service=service,
            video_id=req.video_id,
            feature=req.feature,
            start_sec=req.start_sec,
            duration_sec=req.duration_sec,
            options=options,
            force=req.force,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f'Video processing failed: {exc}') from exc


# ---------------------------------------------------------------------------
# 19. Live Webcam & RTSP Streaming over WebSocket (GPU-only, hot-swap)
# ---------------------------------------------------------------------------
def _resize_max_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame
    scale = max_width / float(frame.shape[1])
    new_h = max(2, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


@app.websocket('/ws/webcam')
async def ws_webcam(websocket: WebSocket) -> None:
    """Receive webcam JPEG frames from browser, process on GPU, stream annotated frames back."""
    await websocket.accept()
    processor = LiveFeatureProcessor(service, feature='detect', options={'model': service.detector_name})
    max_width = 640

    try:
        while True:
            msg = await websocket.receive()
            if msg.get('type') == 'websocket.disconnect':
                break

            if msg.get('text') is not None:
                data = json.loads(msg['text'])
                mtype = data.get('type')
                if mtype == 'config':
                    try:
                        max_width = int(data.get('max_width', max_width))
                        await asyncio.to_thread(
                            processor.configure,
                            str(data.get('feature', processor.feature)),
                            data.get('options') or {},
                        )
                        await websocket.send_json(
                            {'type': 'configured', 'feature': processor.feature, 'options': processor.options}
                        )
                    except Exception as exc:
                        await websocket.send_json({'type': 'error', 'detail': str(exc)})
                elif mtype == 'reset':
                    processor.reset_state()
                    await websocket.send_json({'type': 'reset_ok', 'feature': processor.feature})
                continue

            raw = msg.get('bytes')
            if not raw:
                continue

            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            frame = _resize_max_width(frame, max_width)
            try:
                out_frame, stats = await asyncio.to_thread(processor.process_frame, frame)
                img_url = _bgr_to_data_url(out_frame, quality=80)
                await websocket.send_json({'type': 'frame', 'image': img_url, **stats})
            except Exception as exc:
                await websocket.send_json({'type': 'error', 'detail': str(exc)})
    except WebSocketDisconnect:
        pass


class _LatestFrameReader:
    """Dedicated background reader thread that always retains only the latest RTSP frame."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def get_latest(self) -> tuple[np.ndarray | None, str | None]:
        with self._lock:
            frame = None if self._latest is None else self._latest.copy()
            return frame, self._error

    def _run(self) -> None:
        os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            with self._lock:
                self._error = f'Failed to open RTSP stream: {self.url}'
            return
        try:
            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    with self._lock:
                        self._error = 'RTSP stream ended or lost connection.'
                    break
                with self._lock:
                    self._latest = frame
                    self._error = None
        finally:
            cap.release()


@app.websocket('/ws/rtsp')
async def ws_rtsp(websocket: WebSocket) -> None:
    """Read an RTSP stream server-side, process latest frames on GPU, and push Original + Processed."""
    await websocket.accept()
    processor = LiveFeatureProcessor(service, feature='detect', options={'model': service.detector_name})
    reader: _LatestFrameReader | None = None
    stream_task: asyncio.Task | None = None
    state = {'max_width': 640, 'target_fps': 15.0}

    async def _stop_stream() -> None:
        nonlocal reader, stream_task
        if stream_task is not None:
            stream_task.cancel()
            try:
                await stream_task
            except asyncio.CancelledError:
                pass
            stream_task = None
        if reader is not None:
            await asyncio.to_thread(reader.stop)
            reader = None

    async def _stream_loop(active_reader: _LatestFrameReader) -> None:
        while True:
            t_start = time.perf_counter()
            frame, err = active_reader.get_latest()
            if err is not None:
                await websocket.send_json({'type': 'error', 'detail': err})
                break
            if frame is None:
                await asyncio.sleep(0.03)
                continue
            resized = _resize_max_width(frame, int(state['max_width']))
            try:
                out_frame, stats = await asyncio.to_thread(processor.process_frame, resized)
                await websocket.send_json(
                    {
                        'type': 'frame',
                        'original': _bgr_to_data_url(resized, quality=75),
                        'processed': _bgr_to_data_url(out_frame, quality=80),
                        **stats,
                    }
                )
            except Exception as exc:
                await websocket.send_json({'type': 'error', 'detail': str(exc)})
            min_interval = 1.0 / max(1.0, float(state['target_fps']))
            elapsed = time.perf_counter() - t_start
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)

    try:
        while True:
            data = await websocket.receive_json()
            mtype = data.get('type')
            if mtype == 'start':
                await _stop_stream()
                rtsp_url = str(data.get('url', '')).strip()
                if not rtsp_url:
                    await websocket.send_json({'type': 'error', 'detail': 'RTSP URL is required.'})
                    continue
                state['max_width'] = int(data.get('max_width', 640))
                state['target_fps'] = float(data.get('target_fps', 15.0))
                try:
                    await asyncio.to_thread(
                        processor.configure,
                        str(data.get('feature', processor.feature)),
                        data.get('options') or {},
                    )
                except Exception as exc:
                    await websocket.send_json({'type': 'error', 'detail': str(exc)})
                    continue
                reader = _LatestFrameReader(rtsp_url)
                reader.start()
                stream_task = asyncio.create_task(_stream_loop(reader))
                await websocket.send_json({'type': 'started', 'url': rtsp_url, 'feature': processor.feature})
            elif mtype == 'config':
                if 'max_width' in data:
                    state['max_width'] = int(data['max_width'])
                if 'target_fps' in data:
                    state['target_fps'] = float(data['target_fps'])
                try:
                    await asyncio.to_thread(
                        processor.configure,
                        str(data.get('feature', processor.feature)),
                        data.get('options') or {},
                    )
                    await websocket.send_json(
                        {'type': 'configured', 'feature': processor.feature, 'options': processor.options}
                    )
                except Exception as exc:
                    await websocket.send_json({'type': 'error', 'detail': str(exc)})
            elif mtype == 'reset':
                processor.reset_state()
                await websocket.send_json({'type': 'reset_ok', 'feature': processor.feature})
            elif mtype == 'stop':
                await _stop_stream()
                await websocket.send_json({'type': 'stopped'})
    except WebSocketDisconnect:
        pass
    finally:
        await _stop_stream()
