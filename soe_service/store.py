from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

VAULT_NAMES = ("pa_vault", "oa_vault", "aia_vault", "ea_vault")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SOEPersistentStore:
    """
    Persistent store for SOE Core v1.3 Outer Ring state:
      - 4 isolated role vaults (pa_vault, oa_vault, aia_vault, ea_vault)
      - Issued SHA-256 certificate digests (prevents /v1/execute replay/tampering across restarts)
      - Dynamic policy overrides (e.g. OA auto-approve spend cap)

    Supports PostgreSQL (`postgresql://...`) in private VPC deployments and SQLite locally.
    """

    def __init__(self, db_url: str) -> None:
        self.db_url = db_url
        self.is_postgres = db_url.startswith(("postgres://", "postgresql://"))
        self.backend_name = "postgresql" if self.is_postgres else "sqlite"
        self._ph = "%s" if self.is_postgres else "?"
        self._sqlite_path: Optional[Path] = None

        if not self.is_postgres:
            raw = db_url.removeprefix("sqlite:///").removeprefix("sqlite://")
            self._sqlite_path = Path(raw)
            self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_schema()

    def _connect(self):
        if self.is_postgres:
            try:
                import psycopg  # type: ignore
                return psycopg.connect(self.db_url)
            except ImportError:
                import psycopg2  # type: ignore
                return psycopg2.connect(self.db_url)
        assert self._sqlite_path is not None
        return sqlite3.connect(str(self._sqlite_path))

    def _init_schema(self) -> None:
        ddl = [
            """
            CREATE TABLE IF NOT EXISTS soe_vault_documents (
                vault_name TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (vault_name, doc_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS soe_issued_certificates (
                prov_sha256 TEXT PRIMARY KEY,
                cert_digest TEXT NOT NULL,
                task_id TEXT NOT NULL,
                role TEXT NOT NULL,
                verdict TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS soe_policy_state (
                policy_key TEXT PRIMARY KEY,
                policy_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
        ]
        with self._connect() as conn:
            cur = conn.cursor()
            for stmt in ddl:
                cur.execute(stmt)
            conn.commit()

    # ------------------------------------------------------------------
    # Dynamic Policy State (OA Spend Cap)
    # ------------------------------------------------------------------
    def get_oa_cap(self, default_usd: float) -> float:
        p = self._ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT policy_value FROM soe_policy_state WHERE policy_key = {p}", ("oa_cap_usd",))
            row = cur.fetchone()
        return float(row[0]) if row is not None else float(default_usd)

    def set_oa_cap(self, cap_usd: float) -> None:
        p = self._ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO soe_policy_state (policy_key, policy_value, updated_at)
                VALUES ({p}, {p}, {p})
                ON CONFLICT (policy_key) DO UPDATE
                SET policy_value = EXCLUDED.policy_value,
                    updated_at = EXCLUDED.updated_at
                """,
                ("oa_cap_usd", str(float(cap_usd)), _utc_now()),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Isolated Role Vaults
    # ------------------------------------------------------------------
    def upsert_vault_doc(self, vault_name: str, doc_id: str, content: str, metadata: Dict[str, Any]) -> None:
        p = self._ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO soe_vault_documents (vault_name, doc_id, content, metadata_json, updated_at)
                VALUES ({p}, {p}, {p}, {p}, {p})
                ON CONFLICT (vault_name, doc_id) DO UPDATE
                SET content = EXCLUDED.content,
                    metadata_json = EXCLUDED.metadata_json,
                    updated_at = EXCLUDED.updated_at
                """,
                (vault_name, doc_id, content, json.dumps(metadata, sort_keys=True), _utc_now()),
            )
            conn.commit()

    def list_vault_docs(self, vault_name: str) -> List[Dict[str, Any]]:
        p = self._ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT doc_id, content, metadata_json FROM soe_vault_documents WHERE vault_name = {p} ORDER BY doc_id ASC",
                (vault_name,),
            )
            rows = cur.fetchall()
        return [
            {"doc_id": r[0], "content": r[1], "metadata": json.loads(r[2])}
            for r in rows
        ]

    def vault_counts(self) -> Dict[str, int]:
        counts = {v: 0 for v in VAULT_NAMES}
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("SELECT vault_name, COUNT(*) FROM soe_vault_documents GROUP BY vault_name")
            for vname, cnt in cur.fetchall():
                if vname in counts:
                    counts[vname] = int(cnt)
        return counts

    # ------------------------------------------------------------------
    # Issued SHA-256 Certificates
    # ------------------------------------------------------------------
    def save_certificate(
        self, prov_sha256: str, cert_digest: str, task_id: str, role: str, verdict: str
    ) -> None:
        p = self._ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO soe_issued_certificates (prov_sha256, cert_digest, task_id, role, verdict, created_at)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (prov_sha256) DO UPDATE
                SET cert_digest = EXCLUDED.cert_digest
                """,
                (prov_sha256, cert_digest, task_id, role, verdict, _utc_now()),
            )
            conn.commit()

    def get_certificate_digest(self, prov_sha256: str) -> Optional[str]:
        p = self._ph
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT cert_digest FROM soe_issued_certificates WHERE prov_sha256 = {p}",
                (prov_sha256,),
            )
            row = cur.fetchone()
        return str(row[0]) if row is not None else None
