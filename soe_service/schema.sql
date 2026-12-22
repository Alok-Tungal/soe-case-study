-- SOE v1.3 PostgreSQL Schema for Laravel 11 Cockpit (4 Isolated Vaults + Append-Only PROV-O)

CREATE TABLE IF NOT EXISTS pa_vault (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT UNIQUE NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS oa_vault (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT UNIQUE NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS aia_vault (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT UNIQUE NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ea_vault (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT UNIQUE NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS soe_prov_ledger (
    id BIGSERIAL PRIMARY KEY,
    task_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('PA', 'OA', 'AIA', 'EA')),
    verdict TEXT NOT NULL CHECK (verdict IN ('PASS', 'BLOCK', 'STOP_AND_ASK')),
    j_risk DOUBLE PRECISION NOT NULL,
    u_epistemic DOUBLE PRECISION NOT NULL,
    off_subspace_residual DOUBLE PRECISION NOT NULL,
    prev_hash TEXT NOT NULL,
    prov_sha256 TEXT UNIQUE NOT NULL,
    receipt_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Enforce append-only immutability on the W3C PROV-O ledger
CREATE OR REPLACE FUNCTION reject_prov_ledger_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'soe_prov_ledger is append-only; UPDATE and DELETE are prohibited';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_prov_ledger_immutable ON soe_prov_ledger;
CREATE TRIGGER trg_prov_ledger_immutable
BEFORE UPDATE OR DELETE ON soe_prov_ledger
FOR EACH ROW EXECUTE FUNCTION reject_prov_ledger_mutation();
