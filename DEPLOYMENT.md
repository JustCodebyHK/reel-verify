# Deployment Guide

## Overview
This project consists of two main components:
1. **Frontend**: Flutter Web App (Firebase Hosting)
2. **Backend**: FastAPI with GPU support (Render)

## Prerequisites
- Firebase project created
- Render account with Docker support
- Google Cloud project for Fact Check API
- NVIDIA GPU (for local development) or Render GPU instance

## Firebase Hosting (Flutter Web)

### 1. Build Flutter Web App
```bash
cd mobile_app
flutter build web --release --base-href "/"
```

### 2. Deploy to Firebase
```bash
cd mobile_app
firebase deploy --project=reel-verifier --only hosting
```

**Live URL:** https://reel-verifier.web.app

### Custom Domain (Optional)
1. Go to Firebase Console > Hosting
2. Add custom domain
3. Follow DNS verification steps

## Render Backend Deployment

### 1. Prerequisites
- Render account with Docker support
- GitHub repository connected to Render
- GPU instance (at least 4GB VRAM)

### 2. Environment Variables (Set in Render Dashboard)
```
GOOGLE_FACTCHECK_API_KEY=your_google_factcheck_api_key
KMP_DUPLICATE_LIB_OK=TRUE
PYTHONUNBUFFERED=1
PYTHONDONTWRITEBYTECODE=1
```

### 3. Deploy via Render Dashboard
1. Connect GitHub repo to Render
2. Create new **Web Service**
3. Select **Docker** runtime
4. Set Dockerfile path: `./backend/Dockerfile`
4. Set build context: `./backend`
5. Add environment variables
6. Set health check path: `/health`
7. Deploy

### 4. GPU Support on Render
- Render GPU instances available on paid plans
- Select instance with GPU (e.g., RTX 3090, A100)
- Minimum 4GB VRAM recommended

### 5. Environment Variables (Set in Render Dashboard)
```
GOOGLE_FACTCHECK_API_KEY=your_google_factcheck_api_key
KMP_DUPLICATE_LIB_OK=TRUE
PYTHONUNBUFFERED=1
PYTHONDONTWRITEBYTECODE=1
```

## Local Development

### Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend (Flutter Web)
```bash
cd mobile_app
flutter run -d chrome --web-port 8080
```

## CI/CD Pipeline

### GitHub Actions Workflow
The `.github/workflows/ci-cd.yml` handles:
1. Backend tests & Docker build
2. Flutter web build
3. Deploy to Firebase Hosting (on main branch)
4. Deploy backend to Render (on main branch)

### Required GitHub Secrets
```
RENDER_SERVICE_ID     # From Render dashboard
RENDER_API_KEY        # From Render account settings
FIREBASE_SERVICE_ACCOUNT  # JSON key from Firebase project settings
```

## Environment Variables

### Backend (.env)
```env
GOOGLE_FACTCHECK_API_KEY=your_key_here
KMP_DUPLICATE_LIB_OK=TRUE
PYTHONUNBUFFERED=1
PYTHONDONTWRITEBYTECODE=1
```

### Flutter (lib/main.dart)
```dart
static const String backendBaseUrl = 'https://your-backend-url.onrender.com';
```

## Health Checks
- **Backend**: `GET /health` → `{"status": "ok", "vlm_device": "cuda"}`
- **Frontend**: Loads at root URL

## Monitoring
- Render: Built-in metrics (CPU, Memory, GPU)
- Firebase: Analytics, Performance, Crashlytics
- Logs: Render logs, Firebase Hosting logs

## Troubleshooting

### Backend Issues
1. GPU not detected: Check `nvidia-smi` in container
2. OOM errors: Reduce batch size, use smaller models
3. Timeout: Increase Cloudflare/Render timeout limits

### Frontend Issues
1. CORS errors: Ensure backend CORS allows Firebase domain
2. API calls failing: Check network tab for failed requests
3. Build errors: Run `flutter clean && flutter pub get`

## Scaling Considerations
- **Backend**: Horizontal scaling with multiple workers
- **GPU**: One worker per GPU
- **Queue**: Add Redis + Celery for async processing
- **CDN**: Firebase Hosting includes global CDN

## Cost Optimization
- **Render**: Use spot instances for dev
- **Firebase**: Free tier generous for hosting
- **Models**: Quantize models (INT4/INT8) for smaller size
- **Caching**: Add Redis for repeated queries