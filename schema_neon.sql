-- Schéma créé automatiquement par api/index.py au premier appel.
-- Ce fichier sert uniquement de référence si vous souhaitez inspecter la table dans Neon.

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

CREATE INDEX IF NOT EXISTS idx_comments_received_at ON comments (received_at DESC);
