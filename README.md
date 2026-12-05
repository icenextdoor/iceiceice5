# VANTA — YOLOv6 Vision Studio

A minimal liquid-glass FastAPI web app for YOLOv6 image/video inference, packaged for Railway.

## What's included

- Official YOLOv6 Nano COCO checkpoint (`yolov6n.pt`) fetched during Docker build.
- Image and video upload, confidence threshold, annotated output.
- Fast `/health` and `/api/status` endpoints.
- Optional custom checkpoint mounted at `/data/models/best_ckpt.pt`.
- Training helper and dataset YAML example.

**Important:** The bundled `yolov6n.pt` is a general COCO-pretrained detector. It is not the underwater custom model from the LearnOpenCV article. For classes such as `animal`, `plant`, `rov`, and `trash`, train on your labeled dataset and mount/copy the resulting `best_ckpt.pt` to `/data/models/best_ckpt.pt`. A generic COCO model cannot detect custom classes it was never trained on.

## Local development

The easiest reproducible route is Docker:

```bash
docker build -t vanta-yolov6 .
docker run --rm -p 8080:8080 -e PORT=8080 vanta-yolov6
```

Open `http://localhost:8080`.

## Railway deployment

1. Push this folder to a GitHub repository.
2. In Railway choose **New Project → Deploy from GitHub Repo**.
3. Select the repository. Railway builds the included Dockerfile.
4. In the service settings, generate a public domain.
5. Optional: attach a Railway Volume mounted at `/data` to persist a custom checkpoint.
6. Open the domain and check `/health`.

The service binds to `0.0.0.0:$PORT` and uses one worker to avoid loading multiple copies of PyTorch. The first Docker build downloads YOLOv6 dependencies and the Nano checkpoint, so it may take several minutes. The model file is baked into the image; a Railway volume is only needed for persistent custom weights.

## Custom training

Training should be done on a CUDA GPU machine (for example, a GPU VM or Colab), not on the Railway web service. YOLOv6 training is compute- and memory-intensive. The article's dataset format uses paired `images/{train,valid}` and `labels/{train,valid}` directories with YOLO-format label text files.

Example YAML is in `data/custom.yaml.example`. Clone the same upstream YOLOv6 repository used in the Docker image, install its requirements, then run `train_custom.sh` after setting `DATA_YAML`, `EPOCHS`, and `BATCH`. The script expects `/opt/YOLOv6` to be the YOLOv6 checkout; on a separate machine update that path if needed.

After training, copy `runs/train/exp/weights/best_ckpt.pt` to a Railway Volume at `/data/models/best_ckpt.pt` and copy the matching dataset YAML to `/data/models/dataset.yaml`. The app automatically uses both custom files when they exist.

## Performance and limits

- CPU inference speed depends on Railway CPU allocation, input dimensions, codec, and clip duration. Long videos may be slow; use shorter clips and 640px inference.
- Only one inference subprocess is launched per request; for a public multi-user service, add a job queue and concurrency limits before scaling.
- Upload limit defaults to 180 MB (`MAX_UPLOAD_MB`). Inference timeout defaults to 240 seconds (`INFERENCE_TIMEOUT`).
- `/tmp` is ephemeral. Attach a Railway Volume at `/data` for custom model weights; inference outputs are temporary.
- No hosted system can guarantee 100% uptime or zero latency.

## API

- `GET /` — Web interface
- `GET /health` — Health check
- `GET /api/status` — Model/runtime status
- `POST /api/detect` — multipart form fields: `file`, `confidence`
- `GET /api/result/{job_id}/{filename}` — Annotated result

## License

The web application code is provided as a starter. YOLOv6 and pretrained weights remain subject to their upstream license and terms. Review upstream licensing before commercial deployment.


### Model/runtime version compatibility

The Docker image checks out YOLOv6 tag `0.4.0` and downloads the matching `0.4.0` `yolov6n.pt` checkpoint. Do not mix this runtime with older `0.2.0` checkpoint files: their serialized model classes differ (for example, `SimConv`) and inference can fail during checkpoint deserialization. If using a custom trained checkpoint, train/export it with this same YOLOv6 code version or update the runtime and weights together.
