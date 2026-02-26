\
import io
import os
import json
import math
import re
from typing import List, Tuple, Optional

import fitz  # PyMuPDF
import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response
from google import genai
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

app = FastAPI()

# ===== Env =====
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

# Latence: image plus petite pour Gemini (les coins suffisent)
GEMINI_MAX_PX = int(os.getenv("GEMINI_MAX_PX", "1280"))  # 1024-1600 recommandé
# Qualité: image un peu plus grande pour le rendu final
OUT_MAX_W = int(os.getenv("OUT_MAX_W", "2200"))

# Timeouts / robustesse
GEMINI_TIMEOUT_S = float(os.getenv("GEMINI_TIMEOUT_S", "18"))  # coupe net si lent
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "10"))

# Client Gemini réutilisé (évite overhead)
_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


# =========================
# Utils
# =========================
def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _extract_json(text: str) -> dict:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s, flags=re.I).strip()
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1 or j <= i:
        raise ValueError("JSON introuvable")
    return json.loads(s[i:j + 1])


def _pdf_first_page_to_rgb(pdf_bytes: bytes, max_px: int) -> np.ndarray:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if doc.page_count < 1:
        doc.close()
        raise ValueError("PDF vide")
    page = doc.load_page(0)
    pix = page.get_pixmap(alpha=False)
    doc.close()

    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = img.size
    if max(w, h) > max_px:
        r = max_px / float(max(w, h))
        img = img.resize((int(w * r), int(h * r)), Image.LANCZOS)

    return np.array(img, dtype=np.uint8)


def _rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _auto_orientation_upright(rgb: np.ndarray) -> np.ndarray:
    """
    Détection locale d'orientation (portrait/paysage + redressement grossier) SANS Gemini.
    Objectif: éviter d'appeler Gemini 2-4 fois.
    """
    try:
        img = rgb
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Binarisation robuste aux ombres
        thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 10)
        inv = 255 - thr

        # Ferme les trous (texte)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return rgb

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        h, w = gray.shape[:2]
        if area < (w * h * 0.10):
            # pas assez grand => ne tente pas
            return rgb

        rect = cv2.minAreaRect(cnt)  # ((cx,cy),(rw,rh),angle)
        (rw, rh) = rect[1]
        angle = rect[2]

        # OpenCV: angle dans [-90,0)
        if rw < rh:
            angle = angle  # plutôt portrait
        else:
            angle = angle + 90  # plutôt paysage

        # Redressement
        M = cv2.getRotationMatrix2D(rect[0], angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Si après rotation l'image est "à l'envers" (cas fréquent), on évite un second passage coûteux:
        # heuristique: texte généralement plus sombre en haut qu'en bas (bande supérieure).
        rg = cv2.cvtColor(rotated, cv2.COLOR_RGB2GRAY)
        top = np.mean(rg[: h // 6, :])
        bot = np.mean(rg[-h // 6 :, :])
        if top > bot + 6:  # haut plus clair => probablement inversé
            rotated = cv2.rotate(rotated, cv2.ROTATE_180)

        return rotated
    except Exception:
        return rgb


def _order_corners_xy(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    xs = np.array([p[0] for p in pts], dtype=np.float32)
    ys = np.array([p[1] for p in pts], dtype=np.float32)
    s = xs + ys
    d = xs - ys
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmax(d))]
    bl = pts[int(np.argmin(d))]
    return [tl, tr, br, bl]


def _warp(rgb: np.ndarray, corners_norm: List[dict], max_out_w: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    pts = [(float(c["x"]) * w, float(c["y"]) * h) for c in corners_norm]
    tl, tr, br, bl = _order_corners_xy(pts)

    def dist(a, b) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    maxW = int(round(max(dist(br, bl), dist(tr, tl))))
    maxH = int(round(max(dist(tr, br), dist(tl, bl))))
    maxW = max(1, maxW)
    maxH = max(1, maxH)

    if maxW > max_out_w:
        r = max_out_w / float(maxW)
        maxW = int(round(maxW * r))
        maxH = int(round(maxH * r))

    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(rgb, M, (maxW, maxH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped


def _build_a4_pdf(rgb: np.ndarray) -> bytes:
    pageW, pageH = A4
    margin = 24

    img = Image.fromarray(rgb, mode="RGB")
    iw, ih = img.size

    boxW = pageW - 2 * margin
    boxH = pageH - 2 * margin
    ratio = iw / float(ih)

    drawW = boxW
    drawH = drawW / ratio
    if drawH > boxH:
        drawH = boxH
        drawW = drawH * ratio

    x = (pageW - drawW) / 2.0
    y = (pageH - drawH) / 2.0

    img_buf = io.BytesIO()
    img.save(img_buf, format="JPEG", quality=88, optimize=True)
    img_buf.seek(0)

    pdf_buf = io.BytesIO()
    c = canvas.Canvas(pdf_buf, pagesize=A4)
    c.drawImage(ImageReader(img_buf), x, y, width=drawW, height=drawH)
    c.showPage()
    c.save()
    return pdf_buf.getvalue()


def _gemini_corners(rgb_for_gemini: np.ndarray) -> List[dict]:
    if not _client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY manquante")

    png_bytes = _rgb_to_png_bytes(rgb_for_gemini)

    # Prompt minimal (latence & tokens)
    prompt = (
        "Return ONLY valid JSON: "
        '{"corners":[{"x":0.0,"y":0.0},{"x":0.0,"y":0.0},{"x":0.0,"y":0.0},{"x":0.0,"y":0.0}],'
        '"confidence":0.0}. '
        "Corners order: TL,TR,BR,BL. Coordinates normalized 0..1. No extra text."
    )

    # generation_config réduit: latence + variance
    resp = _client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/png", "data": png_bytes}},
            ],
        }],
        config={
            "temperature": 0,
            "max_output_tokens": 120,
            "top_p": 1,
        },
        timeout=GEMINI_TIMEOUT_S,
    )

    data = _extract_json(getattr(resp, "text", "") or "")
    corners = data.get("corners")
    if not isinstance(corners, list) or len(corners) != 4:
        raise ValueError("corners invalide")

    # clamp
    out = []
    for c in corners:
        out.append({"x": _clamp01(c.get("x", 0.0)), "y": _clamp01(c.get("y", 0.0))})
    return out


# =========================
# API
# =========================
@app.get("/health")
def health():
    return {"ok": True}


@app.post("/api/crop")
async def crop(pdf: UploadFile = File(...)):
    raw = await pdf.read()
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Fichier trop gros (> {MAX_FILE_MB} MB)")

    # Fallback: retourner l'original si traitement échoue
    try:
        # 1) Render PDF -> image pour Gemini (petit) et pour sortie (plus grand)
        rgb_small = _pdf_first_page_to_rgb(raw, max_px=GEMINI_MAX_PX)
        rgb_small = _auto_orientation_upright(rgb_small)

        # 2) Gemini corners (sur image petite)
        corners = _gemini_corners(rgb_small)

        # 3) Pour meilleure qualité, on refait un render plus grand + on applique la même orientation
        rgb_big = _pdf_first_page_to_rgb(raw, max_px=max(OUT_MAX_W, GEMINI_MAX_PX))
        rgb_big = _auto_orientation_upright(rgb_big)

        # 4) Warp sur big (coins sont normalisés => ok)
        warped = _warp(rgb_big, corners, max_out_w=OUT_MAX_W)

        # 5) PDF A4
        out_pdf = _build_a4_pdf(warped)
        return Response(content=out_pdf, media_type="application/pdf")

    except Exception:
        return Response(content=raw, media_type="application/pdf")
