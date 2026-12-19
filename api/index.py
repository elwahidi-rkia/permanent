import json
import logging
import math
import os
import re
import unicodedata
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

try:
    import psycopg
except ImportError:  # pragma: no cover
    psycopg = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("heomi-cloud-api")

BASE_DIR = Path(__file__).resolve().parent.parent
API_DIR = Path(__file__).resolve().parent
MODEL_JSON_PATH = API_DIR / "model_distilled.json"
SEED_JSON_PATH = BASE_DIR / "data" / "avis_export.json"

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
ADMIN_USER = os.getenv("DASHBOARD_ADMIN_USER", "admin")
ADMIN_PASSWORD = os.getenv("DASHBOARD_ADMIN_PASSWORD", "admin123")

SENTIMENT_MAP = {
    "positif": "positive",
    "negatif": "negative",
    "négatif": "negative",
    "neutre": "neutral",
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
}

TOKEN_RE = re.compile(r"(?u)\b\w+\b")

_model_data: dict[str, Any] | None = None
_db_initialized = False
_memory_items: list[dict[str, Any]] | None = None


class CommentIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    source: str = Field(default="unknown", max_length=64)
    customer_id: str = Field(default="anonymous", max_length=64)
    produit: str = Field(default="non_specifie", max_length=64)

    @field_validator("text")
    @classmethod
    def text_non_vide(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Le champ 'text' ne peut pas être vide.")
        return v


class LoginIn(BaseModel):
    identifiant: str
    mot_de_passe: str


def _load_seed_items() -> list[dict[str, Any]]:
    if not SEED_JSON_PATH.is_file():
        return []
    try:
        payload = json.loads(SEED_JSON_PATH.read_text(encoding="utf-8"))
        return list(payload.get("items", []))
    except Exception as exc:
        logger.warning("Impossible de lire avis_export.json : %s", exc)
        return []


def _load_distilled_model() -> dict[str, Any]:
    global _model_data
    if _model_data is None:
        if not MODEL_JSON_PATH.is_file():
            raise RuntimeError("Fichier model_distilled.json introuvable.")
        _model_data = json.loads(MODEL_JSON_PATH.read_text(encoding="utf-8"))
    return _model_data


_POS_WORDS = {
    "excellent", "excellente", "parfait", "parfaite", "super", "genial", "bravo",
    "merci", "rapide", "rapidement", "efficace", "satisfait", "satisfaite",
    "satisfaction", "recommande", "professionnel", "professionnelle", "agreable",
    "top", "impeccable", "clair", "claire", "simple", "facile", "formidable",
    "magnifique", "content", "contente", "ravi", "ravie", "serieux", "serieuse",
    "reactif", "reactive", "fiable", "competente", "competent", "accueillant",
    "aimable", "chaleureux", "excellent", "bon", "bonne", "tres bon", "tres bien",
    "bien", "mieux", "aide", "resolu", "rembourse", "remboursee",
}
_NEG_WORDS = {
    "mauvais", "mauvaise", "nul", "nulle", "catastrophique", "catastrophe",
    "horrible", "terrible", "decu", "decue", "decevant", "decevante", "deception",
    "arnaque", "honte", "scandale", "inacceptable", "inadmissible", "impossible",
    "lent", "lente", "lenteur", "long", "longue", "retard", "retards", "attente",
    "bloquer", "bloque", "bloquee", "refus", "refuse", "refusee", "probleme",
    "problemes", "erreur", "erreurs", "bug", "faute", "meilleur", "desagreable",
    "impoli", "incompetent", "incompetente", "abime", "abimee", "faux", "cher",
    "chere", "inutile", "jamais", "aucun", "aucune", "insatisfait", "insatisfaite",
    "mecontent", "mecontente", "colere", "enerve", "frustre", "frustree",
    "mediocre", "lamentable", "piteux", "honteux", "honteuse", "desole", "plainte",
}
_NEG_WORDS.discard("meilleur")

_NEUTRAL_PHRASES = (
    "sans plus", "moyen", "moyenne", "correct", "correcte", "ordinaire",
    "attendais mieux", "ni bon ni mauvais", "comme prevu", "normal", "normale",
    "demande d'information", "demande d information", "question", "renseignement",
)

_NEGATORS = {"pas", "ne", "n", "jamais", "aucun", "aucune", "sans", "plus", "rien"}


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _lexicon_probs(text: str) -> list[float] | None:
    """Accent- and negation-aware French sentiment cue scorer for insurance reviews."""
    norm = _strip_accents(text.lower())
    norm = re.sub(r"['’]", " ", norm)
    tokens = TOKEN_RE.findall(norm)
    if not tokens:
        return None

    pos_score = 0.0
    neg_score = 0.0
    neu_score = 0.0

    for phrase in _NEUTRAL_PHRASES:
        if _strip_accents(phrase) in norm:
            neu_score += 2.2

    for i, tok in enumerate(tokens):
        window = tokens[max(0, i - 4):i]
        is_negated = any(w in _NEGATORS for w in window)
        # "pas de problème" / "sans problème" => positive
        if tok in {"probleme", "problemes", "souci", "soucis", "erreur", "erreurs", "attente", "retard"} and is_negated:
            pos_score += 1.5
            continue
        if tok in _POS_WORDS:
            if is_negated:
                neg_score += 2.0
            else:
                pos_score += 1.4
        elif tok in _NEG_WORDS:
            if is_negated and tok in {"mauvais", "mauvaise", "nul", "nulle", "decu", "decue"}:
                pos_score += 0.9
            else:
                neg_score += 1.8

    if "pas du tout satisfait" in norm or "pas satisfait" in norm or "pas content" in norm or "pas rembourse" in norm or "aucun suivi" in norm or "trop long" in norm or "trop lent" in norm:
        neg_score += 2.6
    if "tres rapide" in norm or "tres satisfait" in norm or "tres bien" in norm or "je recommande" in norm or "parfait" in norm or "au top" in norm:
        pos_score += 2.2

    total_signal = pos_score + neg_score + neu_score
    if total_signal < 0.8:
        return None

    raw = [neg_score + 0.15, neu_score + 0.2, pos_score + 0.15]
    s = sum(raw)
    return [r / s for r in raw]


def _classify_distilled(text: str) -> tuple[str, float]:
    """Pure-Python TF-IDF (1,2)-gram + LogisticRegression blended with French negation cues."""
    model = _load_distilled_model()
    vocab: dict[str, int] = model["vocab"]
    idf: list[float] = model["idf"]
    coef: list[list[float]] = model["coef"]
    intercept: list[float] = model["intercept"]
    classes: list[str] = model["classes"]

    tokens = TOKEN_RE.findall(text.lower())
    features: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]} {tokens[i + 1]}")

    counts = Counter(features)
    tfidf: dict[int, float] = {}
    norm_sq = 0.0
    for feat, tf in counts.items():
        idx = vocab.get(feat)
        if idx is None:
            continue
        val = (1.0 + math.log(tf)) * idf[idx]
        tfidf[idx] = val
        norm_sq += val * val

    if norm_sq > 0.0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        for idx in tfidf:
            tfidf[idx] *= inv_norm

    scores: list[float] = []
    for c_idx in range(len(classes)):
        row = coef[c_idx]
        s = intercept[c_idx]
        for idx, val in tfidf.items():
            s += val * row[idx]
        scores.append(s)

    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    sum_exp = sum(exps)
    model_probs = [e / sum_exp for e in exps]

    # Map model order to [negative, neutral, positive]
    idx_map = {SENTIMENT_MAP.get(c.lower(), c.lower()): i for i, c in enumerate(classes)}
    ordered_model = [
        model_probs[idx_map.get("negative", 0)],
        model_probs[idx_map.get("neutral", 1)],
        model_probs[idx_map.get("positive", 2)],
    ]
    ordered_labels = ["negative", "neutral", "positive"]

    lex = _lexicon_probs(text)
    if lex is not None:
        blended = [0.35 * ordered_model[i] + 0.65 * lex[i] for i in range(3)]
    else:
        blended = ordered_model

    best_idx = max(range(3), key=lambda i: blended[i])
    return ordered_labels[best_idx], round(float(blended[best_idx]), 4)


def _classify_groq(text: str) -> tuple[str, float] | None:
    """Optional ultra-fast Groq free-tier inference when GROQ_API_KEY is configured."""
    if not GROQ_API_KEY:
        return None

    system_prompt = (
        "Tu es un classificateur de sentiment pour des avis clients d'assurance en français. "
        "Réponds UNIQUEMENT en JSON valide de la forme "
        '{"sentiment":"positive|negative|neutral","confidence":0.92}. '
        "Aucun texte hors JSON."
    )
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_MODEL,
                    "temperature": 0,
                    "max_tokens": 60,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text},
                    ],
                },
            )
        if resp.status_code != 200:
            logger.warning("Groq HTTP %s : fallback sur le modèle distillé.", resp.status_code)
            return None
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        raw_sent = str(parsed.get("sentiment", "")).lower().strip()
        if raw_sent not in SENTIMENT_MAP:
            return None
        conf = float(parsed.get("confidence", 0.85))
        conf = max(0.5, min(0.99, conf))
        return SENTIMENT_MAP[raw_sent], round(conf, 4)
    except Exception as exc:
        logger.warning("Appel Groq échoué (%s) : fallback sur le modèle distillé.", exc)
        return None


def classify_text(text: str) -> tuple[str, float, str]:
    groq_res = _classify_groq(text)
    if groq_res is not None:
        return groq_res[0], groq_res[1], "groq"
    label, conf = _classify_distilled(text)
    return label, conf, "distilled_camembert"


def _use_postgres() -> bool:
    return bool(DATABASE_URL and psycopg is not None)


def _get_memory_store() -> list[dict[str, Any]]:
    global _memory_items
    if _memory_items is None:
        _memory_items = _load_seed_items()
    return _memory_items


def _ensure_pg_ready() -> None:
    global _db_initialized
    if _db_initialized or not _use_postgres():
        return

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY,
                    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    source TEXT NOT NULL DEFAULT 'unknown',
                    customer_id TEXT NOT NULL DEFAULT 'anonymous',
                    text TEXT NOT NULL,
                    sentiment TEXT NOT NULL CHECK (sentiment IN ('positive', 'negative', 'neutral')),
                    confidence REAL NOT NULL,
                    produit TEXT NOT NULL DEFAULT 'non_specifie',
                    resolved BOOLEAN NOT NULL DEFAULT FALSE
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_comments_received_at ON comments (received_at DESC);")
            cur.execute("SELECT COUNT(*) FROM comments;")
            count = int(cur.fetchone()[0])
            if count == 0:
                seed_items = _load_seed_items()
                if seed_items:
                    rows = [
                        (
                            str(it.get("id") or uuid.uuid4()),
                            it.get("received_at") or datetime.now(timezone.utc).isoformat(),
                            str(it.get("source") or "unknown"),
                            str(it.get("customer_id") or "anonymous"),
                            str(it.get("text") or ""),
                            SENTIMENT_MAP.get(str(it.get("sentiment", "neutral")).lower(), "neutral"),
                            float(it.get("confidence", 0.5)),
                            str(it.get("produit") or "non_specifie"),
                            bool(it.get("resolved", False)),
                        )
                        for it in seed_items
                        if str(it.get("text") or "").strip()
                    ]
                    cur.executemany(
                        """
                        INSERT INTO comments (id, received_at, source, customer_id, text, sentiment, confidence, produit, resolved)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO NOTHING;
                        """,
                        rows,
                    )
                    logger.info("Base Neon initialisée avec %d avis réels.", len(rows))
    _db_initialized = True


def _format_dt(val: Any) -> str:
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%dT%H:%M:%S")
    return str(val)[:19]


app = FastAPI(
    title="Heomi — Plateforme Voix du Client (Cloud)",
    description="API légère et rapide pour déploiement permanent gratuit (Vercel + Neon).",
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Système"])
def health_check():
    model_ok = True
    try:
        _load_distilled_model()
    except Exception:
        model_ok = False

    db_mode = "neon_postgres" if _use_postgres() else "demo_memory"
    db_ok = True
    if _use_postgres():
        try:
            _ensure_pg_ready()
            with psycopg.connect(DATABASE_URL) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
        except Exception as exc:
            logger.warning("Healthcheck Neon échoué : %s", exc)
            db_ok = False

    return {
        "status": "ok" if (model_ok and db_ok) else "degraded",
        "model_loaded": model_ok,
        "engine": "groq+distilled" if GROQ_API_KEY else "distilled_camembert",
        "database_connected": db_ok,
        "database_mode": db_mode,
    }


@app.post("/api/login", tags=["Direction"])
def login(payload: LoginIn):
    if payload.identifiant.strip() != ADMIN_USER or payload.mot_de_passe != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Identifiant ou mot de passe incorrect.")
    return {"ok": True, "utilisateur": payload.identifiant.strip()}


@app.post("/comments", tags=["Commentaires"])
def poster_commentaire(comment: CommentIn):
    sentiment_final, confidence, engine = classify_text(comment.text)
    cid = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    if _use_postgres():
        _ensure_pg_ready()
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO comments (id, received_at, source, customer_id, text, sentiment, confidence, produit, resolved)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, FALSE);
                    """,
                    (
                        cid,
                        now_iso,
                        comment.source,
                        comment.customer_id,
                        comment.text,
                        sentiment_final,
                        confidence,
                        comment.produit,
                    ),
                )
    else:
        _get_memory_store().insert(
            0,
            {
                "id": cid,
                "received_at": now_iso,
                "source": comment.source,
                "customer_id": comment.customer_id,
                "text": comment.text,
                "sentiment": sentiment_final,
                "confidence": confidence,
                "produit": comment.produit,
                "resolved": False,
            },
        )

    return {
        "id": cid,
        "text": comment.text,
        "source": comment.source,
        "customer_id": comment.customer_id,
        "sentiment": sentiment_final,
        "confidence": confidence,
        "produit": comment.produit,
        "engine": engine,
    }


@app.get("/comments", tags=["Commentaires"])
def get_comments():
    if _use_postgres():
        _ensure_pg_ready()
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, received_at, source, customer_id, text, sentiment, confidence, produit
                    FROM comments
                    ORDER BY received_at DESC;
                    """
                )
                return [
                    [r[0], _format_dt(r[1]), r[2], r[3], r[4], r[5], round(float(r[6]), 4), r[7]]
                    for r in cur.fetchall()
                ]
    return [
        [it["id"], it["received_at"], it["source"], it["customer_id"], it["text"], it["sentiment"], it["confidence"], it["produit"]]
        for it in _get_memory_store()
    ]


@app.get("/comments/{comment_id}", tags=["Commentaires"])
def get_comment(comment_id: str):
    if _use_postgres():
        _ensure_pg_ready()
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, received_at, source, customer_id, text, sentiment, confidence, produit
                    FROM comments
                    WHERE id = %s
                    LIMIT 1;
                    """,
                    (comment_id,),
                )
                r = cur.fetchone()
                if not r:
                    raise HTTPException(status_code=404, detail="Commentaire introuvable.")
                return [r[0], _format_dt(r[1]), r[2], r[3], r[4], r[5], round(float(r[6]), 4), r[7]]
    for it in _get_memory_store():
        if str(it["id"]) == comment_id:
            return [it["id"], it["received_at"], it["source"], it["customer_id"], it["text"], it["sentiment"], it["confidence"], it["produit"]]
    raise HTTPException(status_code=404, detail="Commentaire introuvable.")


@app.get("/api/avis", tags=["Direction"])
def get_avis_json():
    if _use_postgres():
        _ensure_pg_ready()
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, received_at, source, customer_id, text, sentiment, confidence, produit, resolved
                    FROM comments
                    ORDER BY received_at DESC;
                    """
                )
                items = [
                    {
                        "id": str(r[0]),
                        "received_at": _format_dt(r[1]),
                        "source": r[2],
                        "customer_id": r[3],
                        "text": r[4],
                        "sentiment": r[5],
                        "confidence": round(float(r[6]), 4),
                        "produit": r[7],
                        "resolved": bool(r[8]),
                    }
                    for r in cur.fetchall()
                ]
        return {"items": items, "total": len(items)}

    items = _get_memory_store()
    return {"items": items, "total": len(items)}


@app.post("/api/avis/{comment_id}/resolve", tags=["Direction"])
def toggle_resolve_avis(comment_id: str):
    if _use_postgres():
        _ensure_pg_ready()
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE comments
                    SET resolved = NOT resolved
                    WHERE id = %s
                    RETURNING resolved;
                    """,
                    (comment_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise HTTPException(status_code=404, detail="Commentaire introuvable.")
                return {"id": comment_id, "resolved": bool(row[0])}

    for it in _get_memory_store():
        if str(it["id"]) == comment_id:
            it["resolved"] = not bool(it.get("resolved", False))
            return {"id": comment_id, "resolved": it["resolved"]}
    raise HTTPException(status_code=404, detail="Commentaire introuvable.")


@app.get("/stats", tags=["Analytique"])
def get_stats():
    if _use_postgres():
        _ensure_pg_ready()
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*),
                        COUNT(*) FILTER (WHERE sentiment = 'positive'),
                        COUNT(*) FILTER (WHERE sentiment = 'negative'),
                        COUNT(*) FILTER (WHERE sentiment = 'neutral'),
                        COALESCE(ROUND(AVG(confidence)::numeric, 4), 0)
                    FROM comments;
                    """
                )
                summary = cur.fetchone()
                cur.execute(
                    """
                    SELECT
                        produit,
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE sentiment = 'positive'),
                        COUNT(*) FILTER (WHERE sentiment = 'negative')
                    FROM comments
                    GROUP BY produit
                    ORDER BY total DESC;
                    """
                )
                by_product = cur.fetchall()
        total = int(summary[0] or 0)
        positives = int(summary[1] or 0)
        negatives = int(summary[2] or 0)
        neutrals = int(summary[3] or 0)
        avg_conf = float(summary[4] or 0.0) if total else 0.0
        return {
            "total": total,
            "positives": positives,
            "negatives": negatives,
            "neutrals": neutrals,
            "satisfaction_rate": round(positives / total * 100, 1) if total else 0.0,
            "avg_confidence": avg_conf,
            "by_product": [
                {
                    "produit": r[0],
                    "total": int(r[1]),
                    "positives": int(r[2]),
                    "negatives": int(r[3]),
                }
                for r in by_product
            ],
        }

    items = _get_memory_store()
    total = len(items)
    positives = sum(1 for x in items if x.get("sentiment") == "positive")
    negatives = sum(1 for x in items if x.get("sentiment") == "negative")
    neutrals = sum(1 for x in items if x.get("sentiment") == "neutral")
    avg_conf = round(sum(float(x.get("confidence", 0.0)) for x in items) / total, 4) if total else 0.0
    grouped: dict[str, dict[str, int]] = {}
    for x in items:
        prod = str(x.get("produit") or "non_specifie")
        bucket = grouped.setdefault(prod, {"total": 0, "positives": 0, "negatives": 0})
        bucket["total"] += 1
        if x.get("sentiment") == "positive":
            bucket["positives"] += 1
        elif x.get("sentiment") == "negative":
            bucket["negatives"] += 1
    by_product = [
        {"produit": p, **vals}
        for p, vals in sorted(grouped.items(), key=lambda kv: kv[1]["total"], reverse=True)
    ]
    return {
        "total": total,
        "positives": positives,
        "negatives": negatives,
        "neutrals": neutrals,
        "satisfaction_rate": round(positives / total * 100, 1) if total else 0.0,
        "avg_confidence": avg_conf,
        "by_product": by_product,
    }
