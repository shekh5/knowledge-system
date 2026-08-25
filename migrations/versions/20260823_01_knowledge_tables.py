"""Create the knowledge system catalog tables.

Only the catalog lives here. The vector table (``langchain_pg_embedding``) is created
and owned by LangChain's PGVector integration on first use, so migrating it from this
side would fight the library for ownership.
"""

import sqlalchemy as sa
from alembic import op

revision = "20260823_01"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "kb_collections",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("description", sa.String(500), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_kb_collections_name", "kb_collections", ["name"], unique=True)

    op.create_table(
        "kb_documents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "collection_id",
            sa.String(36),
            sa.ForeignKey("kb_collections.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("session_id", sa.String(64), nullable=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("document_type", sa.String(30), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("file_path", sa.String(1024), nullable=False, server_default=""),
        sa.Column("byte_size", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(20), nullable=False, server_default="queued"),
        sa.Column("error", sa.String(1000), nullable=True),
        sa.Column("unit_label", sa.String(30), nullable=False, server_default="section"),
        sa.Column("unit_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("extracted_chars", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "collection_id", "content_sha256", name="uq_kb_document_content"
        ),
    )
    op.create_index("ix_kb_documents_collection_id", "kb_documents", ["collection_id"])
    op.create_index("ix_kb_documents_session_id", "kb_documents", ["session_id"])
    op.create_index("ix_kb_documents_status", "kb_documents", ["status"])
    op.create_index(
        "ix_kb_documents_collection_status", "kb_documents", ["collection_id", "status"]
    )

    op.create_table(
        "kb_chunks",
        sa.Column("id", sa.String(100), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(36),
            sa.ForeignKey("kb_documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("collection_id", sa.String(36), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("location", sa.String(300), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
    )
    op.create_index("ix_kb_chunks_document_id", "kb_chunks", ["document_id"])
    op.create_index("ix_kb_chunks_collection_id", "kb_chunks", ["collection_id"])
    op.create_index(
        "ix_kb_chunks_collection_document", "kb_chunks", ["collection_id", "document_id"]
    )
    op.create_index(
        "ix_kb_chunks_document_ordinal", "kb_chunks", ["document_id", "ordinal"]
    )

    op.create_table(
        "kb_prompt_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("request_id", sa.String(36), nullable=False),
        sa.Column("prompt_name", sa.String(80), nullable=False),
        sa.Column("prompt_version", sa.String(20), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("git_commit", sa.String(40), nullable=False, server_default=""),
        sa.Column("llm_model", sa.String(120), nullable=False, server_default=""),
        sa.Column("question", sa.Text(), nullable=False, server_default=""),
        sa.Column("answer", sa.Text(), nullable=False, server_default=""),
        sa.Column("claim_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("supported_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("repair_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_kb_prompt_runs_request_id", "kb_prompt_runs", ["request_id"])
    op.create_index("ix_kb_prompt_runs_created_at", "kb_prompt_runs", ["created_at"])


def downgrade() -> None:
    op.drop_table("kb_prompt_runs")
    op.drop_table("kb_chunks")
    op.drop_table("kb_documents")
    op.drop_table("kb_collections")
