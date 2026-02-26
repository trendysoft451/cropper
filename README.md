# saisie-auto-ticket-cropper

Micro-service FastAPI (Render) : détourage/redressement de ticket de caisse via Gemini (coins) + OpenCV.

## Endpoints
- GET /health
- POST /api/crop  (multipart/form-data, champ `pdf`) -> renvoie un PDF A4 recadré

## Variables d'env
- GEMINI_API_KEY (obligatoire)
- GEMINI_MODEL (défaut: gemini-2.5-flash)
- GEMINI_MAX_PX (défaut: 1280)  # plus petit = plus rapide
- GEMINI_TIMEOUT_S (défaut: 18)
- OUT_MAX_W (défaut: 2200)
- MAX_FILE_MB (défaut: 10)
