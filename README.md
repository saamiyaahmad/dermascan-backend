# DermaScan AI — backend starter

FastAPI inference service for the TriHybrid model in `First_Review_FIXED(1).ipynb`.

## Before running

1. Copy your trained `best_model.pth` to `backend/models/best_model.pth` (this project folder's `models/` directory).
2. Use Python 3.11 in a virtual environment.
3. Install dependencies. PyTorch wheels vary by OS and hardware; if the pinned CPU wheel is not appropriate, install the compatible PyTorch/torchvision pair from the official PyTorch selector, then install the remaining packages.
4. Run the service and inspect `/health`. It must report `"model_loaded": true` before inference will work.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to test `POST /predict`.

## API

- `GET /health`
- `GET /classes`
- `POST /predict` with multipart form field `file`
- Optional `?include_heatmap=true` generates Grad-CAM; it is slower and may fail independently of classification.

The checkpoint stores `class_names`, `num_classes`, `model_name`, and `model_state_dict`. The service reads the class order from that checkpoint and uses strict state-dictionary loading.

## Frontend environment

Set `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000` for local Next.js development. Set it to the deployed API base URL in Vercel. Set backend `FRONTEND_ORIGINS` to a comma-separated list of exact allowed frontend origins, including the production Vercel origin.

## Docker / Hugging Face Spaces

Put this folder's files into a Docker Space, including the model checkpoint if permitted by your project policy. Configure the Space to expose port 7860. The Dockerfile runs Uvicorn on `0.0.0.0`.

## Important limitations

This is an academic educational prototype, not a medical device. Softmax outputs are not calibrated clinical probabilities. A benign-category prediction or low model score cannot rule out skin cancer. Do not use it to make medical decisions.
