"""UniFace FastAPI server and interactive demo UI."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import os
import time
from typing import Any

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import numpy as np
import onnxruntime as ort

from uniface import (
    SCRFD,
    AdaFace,
    AgeGender,
    ArcFace,
    AuraFace,
    BlazeFace,
    CenterFace,
    EdgeFace,
    Face,
    FaceAnalyzer,
    HyperFace,
    MobileFace,
    RetinaFace,
    SphereFace,
    YOLOv5Face,
    YOLOv8Face,
    __version__,
    compute_similarity,
)

load_dotenv()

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


class UniFaceService:
    """Manages UniFace FaceAnalyzer lifecycle and inference."""

    def __init__(self) -> None:
        self.detector_name = DETECTOR_NAME
        self.recognizer_name = RECOGNIZER_NAME
        self.enable_age_gender = ENABLE_AGE_GENDER
        self.analyzer: FaceAnalyzer | None = None

    def load(self) -> None:
        """Initialize detector, recognizer, and optional predictors on GPU only (no CPU fallback)."""
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls(cuda=True, cudnn=True)

        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError(
                'CUDAExecutionProvider is not available in onnxruntime. '
                'GPU execution is required and CPU fallback is disabled.'
            )

        detector_cls = DETECTOR_REGISTRY.get(self.detector_name)
        if detector_cls is None:
            raise ValueError(
                f'Unsupported UNIFACE_DETECTOR={self.detector_name!r}. '
                f'Choose from: {", ".join(sorted(DETECTOR_REGISTRY))}'
            )

        recognizer_cls = RECOGNIZER_REGISTRY.get(self.recognizer_name)
        if recognizer_cls is None:
            raise ValueError(
                f'Unsupported UNIFACE_RECOGNIZER={self.recognizer_name!r}. '
                f'Choose from: {", ".join(sorted(RECOGNIZER_REGISTRY))}'
            )

        detector = detector_cls(providers=GPU_PROVIDERS)
        recognizer = recognizer_cls(providers=GPU_PROVIDERS)
        predictors = [AgeGender(providers=GPU_PROVIDERS)] if self.enable_age_gender else []

        self._assert_gpu_session(self.detector_name, detector)
        self._assert_gpu_session(self.recognizer_name, recognizer)
        for predictor in predictors:
            self._assert_gpu_session(predictor.__class__.__name__, predictor)

        self.analyzer = FaceAnalyzer(
            detector=detector,
            recognizer=recognizer,
            predictors=predictors,
        )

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

    def get_active_providers(self) -> dict[str, list[str]]:
        """Return active ONNX Runtime providers for each loaded model."""
        if self.analyzer is None:
            return {}
        providers: dict[str, list[str]] = {}
        if getattr(self.analyzer.detector, 'session', None) is not None:
            providers['detector'] = self.analyzer.detector.session.get_providers()
        if self.analyzer.recognizer is not None and getattr(self.analyzer.recognizer, 'session', None) is not None:
            providers['recognizer'] = self.analyzer.recognizer.session.get_providers()
        for predictor in self.analyzer.predictors:
            if getattr(predictor, 'session', None) is not None:
                providers[predictor.__class__.__name__.lower()] = predictor.session.get_providers()
        return providers

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        include_embedding: bool = False,
        include_annotated: bool = False,
    ) -> dict[str, Any]:
        """Run full face analysis on a BGR image."""
        if self.analyzer is None:
            raise RuntimeError('UniFace service is not initialized.')

        faces = self.analyzer.analyze(image_bgr)
        serialized = [self._serialize_face(face, include_embedding=include_embedding) for face in faces]

        result: dict[str, Any] = {
            'face_count': len(serialized),
            'faces': serialized,
        }
        if include_annotated:
            annotated = self._annotate_image(image_bgr, faces)
            result['annotated_image'] = self._bgr_to_data_url(annotated)
        return result

    def extract_primary_face(self, image_bgr: np.ndarray) -> Face:
        """Detect faces and return the largest face with a valid embedding."""
        if self.analyzer is None:
            raise RuntimeError('UniFace service is not initialized.')

        faces = self.analyzer.analyze(image_bgr)
        if not faces:
            raise HTTPException(status_code=422, detail='No face detected in image.')

        def _area(face: Face) -> float:
            x1, y1, x2, y2 = face.bbox
            return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))

        primary = max(faces, key=_area)
        if primary.embedding is None:
            raise HTTPException(status_code=422, detail='Failed to extract face embedding.')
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
        if face.gender is not None:
            item['gender'] = int(face.gender)
            item['sex'] = face.sex
        if face.embedding is not None:
            emb = np.asarray(face.embedding, dtype=np.float32).reshape(-1)
            item['embedding_dim'] = int(emb.shape[0])
            if include_embedding:
                item['embedding'] = emb.tolist()
        return item

    @staticmethod
    def _annotate_image(image_bgr: np.ndarray, faces: list[Face]) -> np.ndarray:
        canvas = image_bgr.copy()
        for idx, face in enumerate(faces, start=1):
            x1, y1, x2, y2 = [int(round(v)) for v in face.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (56, 189, 248), 2)
            for lx, ly in face.landmarks:
                cv2.circle(canvas, (int(round(lx)), int(round(ly))), 2, (34, 197, 94), -1)

            parts = [f'#{idx} {face.confidence:.2f}']
            if face.sex is not None:
                parts.append(face.sex)
            if face.age is not None:
                parts.append(f'{face.age}y')
            label = ' | '.join(parts)

            cv2.putText(
                canvas,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (56, 189, 248),
                2,
                cv2.LINE_AA,
            )
        return canvas

    @staticmethod
    def _bgr_to_data_url(image_bgr: np.ndarray) -> str:
        ok, buf = cv2.imencode('.jpg', image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError('Failed to encode annotated image.')
        b64 = base64.b64encode(buf.tobytes()).decode('ascii')
        return f'data:image/jpeg;base64,{b64}'


service = UniFaceService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title='UniFace Analysis & Recognition Service',
    description='Unified ONNX-based face detection, recognition, and attribute analysis API',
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


async def _read_upload_bgr(upload: UploadFile) -> np.ndarray:
    raw = await upload.read()
    if not raw:
        raise HTTPException(status_code=400, detail=f'Empty file: {upload.filename}')
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail=f'Invalid image: {upload.filename}')
    return img


@app.get('/health')
async def health() -> dict[str, Any]:
    """Return service health and runtime configuration."""
    return {
        'status': 'ok',
        'version': __version__,
        'model_loaded': service.analyzer is not None,
        'detector': service.detector_name,
        'recognizer': service.recognizer_name,
        'age_gender_enabled': service.enable_age_gender,
        'default_threshold': VERIFY_THRESHOLD,
        'gpu_only': True,
        'onnxruntime_version': ort.__version__,
        'onnxruntime_providers': ort.get_available_providers(),
        'active_providers': service.get_active_providers(),
    }


@app.post('/api/analyze')
@app.post('/analyze')
async def analyze(
    file: UploadFile = File(...),
    include_embedding: bool = Form(False),
    include_annotated: bool = Form(True),
) -> dict[str, Any]:
    """Detect and analyze all faces in an uploaded image."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    result = service.analyze_image(
        img,
        include_embedding=include_embedding,
        include_annotated=include_annotated,
    )
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.post('/api/embed')
@app.post('/embed')
async def embed(file: UploadFile = File(...)) -> dict[str, Any]:
    """Extract a normalized face embedding for the primary detected face."""
    start = time.perf_counter()
    img = await _read_upload_bgr(file)
    face = service.extract_primary_face(img)
    result = service._serialize_face(face, include_embedding=True)
    result['elapsed_ms'] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.post('/api/verify')
@app.post('/verify')
async def verify(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    threshold: float = Form(VERIFY_THRESHOLD),
) -> dict[str, Any]:
    """Verify whether two uploaded images belong to the same person."""
    start = time.perf_counter()
    img1 = await _read_upload_bgr(image1)
    img2 = await _read_upload_bgr(image2)

    face1 = service.extract_primary_face(img1)
    face2 = service.extract_primary_face(img2)
    similarity = float(compute_similarity(face1.embedding, face2.embedding))

    return {
        'verified': bool(similarity >= threshold),
        'similarity': round(similarity, 6),
        'threshold': threshold,
        'image1': service._serialize_face(face1, include_embedding=False),
        'image2': service._serialize_face(face2, include_embedding=False),
        'elapsed_ms': round((time.perf_counter() - start) * 1000, 2),
    }


DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>UniFace API Demo</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      padding: 2rem 1rem;
    }
    .container { max-width: 1080px; margin: 0 auto; }
    h1 { margin: 0 0 0.25rem; font-size: 1.75rem; }
    h2 { margin: 0 0 0.5rem; font-size: 1.15rem; }
    .subtitle { color: var(--muted); margin: 0 0 1.5rem; }
    .subtitle a { color: var(--accent); text-decoration: none; }
    .subtitle a:hover { text-decoration: underline; }
    .endpoint {
      display: inline-block;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.78rem;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.3);
      border-radius: 6px;
      padding: 0.15rem 0.45rem;
      margin-bottom: 0.75rem;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1.25rem;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      display: flex;
      flex-direction: column;
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 0.5rem;
    }
    label { display: block; font-size: 0.88rem; color: var(--muted); margin-bottom: 0.35rem; }
    .checkbox-row {
      display: flex;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 0.75rem;
    }
    .checkbox-row label {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      margin: 0;
      color: var(--text);
      cursor: pointer;
    }
    input[type="file"], input[type="number"] {
      width: 100%;
      padding: 0.5rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0b1220;
      color: var(--text);
      margin-bottom: 0.75rem;
    }
    button {
      background: var(--accent);
      color: #082f49;
      border: 0;
      border-radius: 8px;
      padding: 0.55rem 1rem;
      font-weight: 600;
      cursor: pointer;
    }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    pre {
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.75rem;
      overflow-x: auto;
      max-height: 300px;
      font-size: 0.82rem;
      margin: 0.75rem 0 0;
    }
    img.preview {
      max-width: 100%;
      border-radius: 8px;
      border: 1px solid var(--border);
      margin-top: 0.75rem;
    }
    .badge {
      display: inline-block;
      padding: 0.2rem 0.6rem;
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.82rem;
    }
    .ok { background: rgba(34, 197, 94, 0.2); color: var(--ok); }
    .err { background: rgba(239, 68, 68, 0.2); color: var(--err); }
  </style>
</head>
<body>
  <div class="container">
    <h1>UniFace API Demo</h1>
    <p class="subtitle">
      Basic UI for all UniFace endpoints &bull;
      <a href="/docs" target="_blank">Swagger Docs</a> &bull;
      <a href="/openapi.json" target="_blank">OpenAPI JSON</a>
    </p>

    <div class="grid">
      <!-- 1. Health -->
      <div class="card">
        <div class="card-header">
          <h2>1. Service Health</h2>
          <span id="healthBadge" class="badge">Checking...</span>
        </div>
        <div><span class="endpoint">GET /health</span></div>
        <div><button id="healthBtn" type="button">Refresh Health</button></div>
        <pre id="healthOut">Loading...</pre>
      </div>

      <!-- 2. Analyze -->
      <div class="card">
        <h2>2. Analyze Faces</h2>
        <div><span class="endpoint">POST /api/analyze</span></div>
        <form id="analyzeForm">
          <label for="analyzeFile">Face Image</label>
          <input id="analyzeFile" type="file" name="file" accept="image/*" required />
          <div class="checkbox-row">
            <label><input type="checkbox" name="include_annotated" checked /> Annotated image</label>
            <label><input type="checkbox" name="include_embedding" /> Include embedding</label>
          </div>
          <button type="submit">Run Analyze</button>
        </form>
        <img id="annotatedPreview" class="preview" style="display:none" alt="Annotated faces" />
        <pre id="analyzeOut">Upload an image to detect faces, landmarks, and age/gender.</pre>
      </div>

      <!-- 3. Embed -->
      <div class="card">
        <h2>3. Extract Embedding</h2>
        <div><span class="endpoint">POST /api/embed</span></div>
        <form id="embedForm">
          <label for="embedFile">Face Image (primary face)</label>
          <input id="embedFile" type="file" name="file" accept="image/*" required />
          <button type="submit">Extract Embedding</button>
        </form>
        <div id="embedBadge" style="margin-top:0.75rem"></div>
        <pre id="embedOut">Upload an image to extract its normalized face embedding.</pre>
      </div>

      <!-- 4. Verify -->
      <div class="card">
        <h2>4. Verify Two Faces</h2>
        <div><span class="endpoint">POST /api/verify</span></div>
        <form id="verifyForm">
          <label for="img1">Image 1</label>
          <input id="img1" type="file" name="image1" accept="image/*" required />
          <label for="img2">Image 2</label>
          <input id="img2" type="file" name="image2" accept="image/*" required />
          <label for="threshold">Cosine Similarity Threshold</label>
          <input id="threshold" type="number" name="threshold" step="0.01" value="0.4" />
          <button type="submit">Verify Match</button>
        </form>
        <div id="verifyBadge" style="margin-top:0.75rem"></div>
        <pre id="verifyOut">Upload two face images to compare similarity.</pre>
      </div>
    </div>
  </div>
  <script>
    async function loadHealth() {
      const out = document.getElementById('healthOut');
      const badge = document.getElementById('healthBadge');
      badge.className = 'badge';
      badge.textContent = 'Checking...';
      try {
        const res = await fetch('/health');
        const data = await res.json();
        badge.className = res.ok && data.status === 'ok' ? 'badge ok' : 'badge err';
        badge.textContent = res.ok ? 'ONLINE' : `HTTP ${res.status}`;
        out.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        badge.className = 'badge err';
        badge.textContent = 'ERROR';
        out.textContent = String(err);
      }
    }

    document.getElementById('healthBtn').addEventListener('click', loadHealth);
    loadHealth();

    document.getElementById('analyzeForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const out = document.getElementById('analyzeOut');
      const img = document.getElementById('annotatedPreview');
      const form = e.target;
      out.textContent = 'Analyzing...';
      img.style.display = 'none';
      const fd = new FormData();
      fd.append('file', form.file.files[0]);
      fd.append('include_annotated', form.include_annotated.checked ? 'true' : 'false');
      fd.append('include_embedding', form.include_embedding.checked ? 'true' : 'false');
      try {
        const res = await fetch('/api/analyze', { method: 'POST', body: fd });
        const data = await res.json();
        if (data.annotated_image) {
          img.src = data.annotated_image;
          img.style.display = 'block';
          delete data.annotated_image;
        }
        if (Array.isArray(data.faces)) {
          data.faces = data.faces.map((f) => {
            if (Array.isArray(f.embedding) && f.embedding.length > 8) {
              return { ...f, embedding_preview: f.embedding.slice(0, 8), embedding: `[${f.embedding.length} floats]` };
            }
            return f;
          });
        }
        out.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        out.textContent = String(err);
      }
    });

    document.getElementById('embedForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const out = document.getElementById('embedOut');
      const badge = document.getElementById('embedBadge');
      out.textContent = 'Extracting embedding...';
      badge.innerHTML = '';
      const fd = new FormData(e.target);
      try {
        const res = await fetch('/api/embed', { method: 'POST', body: fd });
        const data = await res.json();
        if (res.ok && data.embedding_dim) {
          badge.innerHTML = `<span class="badge ok">${data.embedding_dim}-D VECTOR (${data.elapsed_ms} ms)</span>`;
          if (Array.isArray(data.embedding) && data.embedding.length > 8) {
            data.embedding_preview = data.embedding.slice(0, 8);
            data.embedding = `[${data.embedding.length} floats]`;
          }
        } else {
          badge.innerHTML = `<span class="badge err">HTTP ${res.status}</span>`;
        }
        out.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        badge.innerHTML = '<span class="badge err">ERROR</span>';
        out.textContent = String(err);
      }
    });

    document.getElementById('verifyForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const out = document.getElementById('verifyOut');
      const badge = document.getElementById('verifyBadge');
      out.textContent = 'Comparing...';
      badge.innerHTML = '';
      const fd = new FormData(e.target);
      try {
        const res = await fetch('/api/verify', { method: 'POST', body: fd });
        const data = await res.json();
        if (typeof data.verified === 'boolean') {
          badge.innerHTML = data.verified
            ? `<span class="badge ok">MATCH (${data.similarity})</span>`
            : `<span class="badge err">NO MATCH (${data.similarity})</span>`;
        } else {
          badge.innerHTML = `<span class="badge err">HTTP ${res.status}</span>`;
        }
        out.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        badge.innerHTML = '<span class="badge err">ERROR</span>';
        out.textContent = String(err);
      }
    });
  </script>
</body>
</html>
"""


@app.get('/', response_class=HTMLResponse)
async def index() -> str:
    """Serve the interactive UniFace demo page."""
    return DEMO_HTML
