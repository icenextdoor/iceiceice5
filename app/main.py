from __future__ import annotations
import os, uuid, shutil, subprocess, time
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = Path(os.getenv('UPLOAD_DIR', '/tmp/yolov6_uploads'))
OUTPUTS = Path(os.getenv('OUTPUT_DIR', '/tmp/yolov6_outputs'))
MODEL_DIR = Path(os.getenv('MODEL_DIR', '/data/models'))
YOLO_DIR = Path(os.getenv('YOLOV6_DIR', '/opt/YOLOv6'))
WEIGHTS = Path(os.getenv('MODEL_WEIGHTS', str(ROOT / 'weights/yolov6n.pt')))
for p in (UPLOADS, OUTPUTS, MODEL_DIR): p.mkdir(parents=True, exist_ok=True)

app = FastAPI(title='VANTA — YOLOv6 Studio', version='1.0.0')
app.mount('/static', StaticFiles(directory=str(ROOT / 'app' / 'static'), check_dir=False), name='static')
templates = Jinja2Templates(directory=str(ROOT / 'app' / 'templates'))
started = time.time()
MAX_UPLOAD = int(os.getenv('MAX_UPLOAD_MB', '180')) * 1024 * 1024
ALLOWED = {'.jpg','.jpeg','.png','.webp','.bmp','.mp4','.mov','.avi','.mkv','.webm'}


def active_weights() -> Path:
    custom = MODEL_DIR / 'best_ckpt.pt'
    return custom if custom.is_file() and custom.stat().st_size > 1_000_000 else WEIGHTS

def active_data_yaml() -> Path:
    custom_yaml = MODEL_DIR / 'dataset.yaml'
    return custom_yaml if active_weights() != WEIGHTS and custom_yaml.is_file() else YOLO_DIR / 'data' / 'coco.yaml'


def locate_result(run_dir: Path, stem: str) -> Optional[Path]:
    if not run_dir.exists(): return None
    files = [p for p in run_dir.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.mp4','.avi','.mov'}]
    if not files: return None
    exact = [p for p in files if p.stem == stem or p.stem.startswith(stem)]
    return max(exact or files, key=lambda p: p.stat().st_mtime)

@app.get('/', response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse('index.html', {'request': request})

@app.get('/health')
async def health():
    return {'status':'ok', 'uptime_seconds': round(time.time()-started,1), 'weights_present': active_weights().exists(), 'custom_model': active_weights() != WEIGHTS}

@app.get('/api/status')
async def status():
    return {'engine':'YOLOv6', 'weights':active_weights().name, 'model_ready':active_weights().exists(), 'custom_model':active_weights() != WEIGHTS, 'runtime':'CPU', 'max_upload_mb':MAX_UPLOAD//(1024*1024)}

@app.post('/api/detect')
async def detect(file: UploadFile = File(...), confidence: float = Form(0.25)):
    if not 0.05 <= confidence <= 0.95:
        raise HTTPException(400, 'Confidence must be between 0.05 and 0.95')
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, 'Upload an image or video (JPG, PNG, WEBP, MP4, MOV, AVI, MKV).')
    job = uuid.uuid4().hex[:12]
    input_path = UPLOADS / f'{job}{suffix}'
    output_dir = OUTPUTS / job
    output_dir.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with input_path.open('wb') as dst:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD: raise HTTPException(413, f'File exceeds {MAX_UPLOAD//(1024*1024)} MB limit.')
                dst.write(chunk)
    except Exception:
        input_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    weights = active_weights()
    if not weights.exists():
        input_path.unlink(missing_ok=True)
        raise HTTPException(503, 'Model weights are missing. Check the deployment build logs.')
    if not (YOLO_DIR / 'tools' / 'infer.py').exists():
        raise HTTPException(503, 'YOLOv6 runtime was not installed correctly.')

    cmd = [os.getenv('PYTHON', 'python'), 'tools/infer.py', '--weights', str(weights), '--source', str(input_path), '--yaml', str(active_data_yaml()), '--img-size', '640', '--conf-thres', str(confidence), '--iou-thres', '0.45', '--device', 'cpu', '--save-dir', str(output_dir)]
    try:
        proc = subprocess.run(cmd, cwd=str(YOLO_DIR), capture_output=True, text=True, timeout=int(os.getenv('INFERENCE_TIMEOUT', '240')))
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or 'Inference failed')[-1800:]
            raise HTTPException(500, f'YOLOv6 inference failed: {detail}')
        result = locate_result(output_dir, input_path.stem)
        if result is None:
            # Some YOLOv6 revisions use their default runs/inference directory.
            result = locate_result(YOLO_DIR / 'runs' / 'inference', input_path.stem)
        if result is None:
            raise HTTPException(500, 'Inference finished but no annotated output was produced.')
        media = 'video' if result.suffix.lower() in {'.mp4','.avi','.mov'} else 'image'
        return {'ok':True, 'job_id':job, 'kind':media, 'filename':result.name, 'result_url':f'/api/result/{job}/{result.name}', 'model':weights.name, 'confidence':confidence}
    except subprocess.TimeoutExpired:
        raise HTTPException(504, 'Inference timed out. Try a shorter video or smaller input.')
    finally:
        input_path.unlink(missing_ok=True)

@app.get('/api/result/{job_id}/{filename}')
async def result_file(job_id: str, filename: str):
    if not job_id.isalnum() or Path(filename).name != filename:
        raise HTTPException(400, 'Invalid result path')
    candidates = list((OUTPUTS / job_id).glob(filename))
    if not candidates:
        # Search default YOLOv6 output for versions which ignore --save-dir.
        candidates = list((YOLO_DIR / 'runs' / 'inference').rglob(filename)) if (YOLO_DIR / 'runs' / 'inference').exists() else []
    if not candidates or not candidates[0].is_file(): raise HTTPException(404, 'Result not found')
    return FileResponse(candidates[0], filename=filename)

@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse({'detail':exc.detail}, status_code=exc.status_code)
