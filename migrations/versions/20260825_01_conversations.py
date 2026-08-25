"""Persist chat threads so conversations survive a page reload.

``kb_messages.answer_json`` stores the assistant turn's full AnswerResult. A reloaded
thread must render with its citations intact, and re-deriving them would mean re-running
the model against a corpus that may since have changed.
"""

import sqlalchemy as sa
from alembic import op

revision = "20260825_01"
down_revision = "20260823_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "kb_conversations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "collection_id",
            sa.String(36),
            sa.ForeignKey("kb_collections.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "title", sa.String(200), nullable=False, server_default="New conversation"
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_kb_conversations_collection_id", "kb_conversations", ["collection_id"]
    )
    # The sidebar lists most-recent-first.
    op.create_index("ix_kb_conversations_updated_at", "kb_conversations", ["updated_at"])

    op.create_table(
        "kb_messages",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.String(36),
            sa.ForeignKey("kb_conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False, server_default=""),
        sa.Column("request_id", sa.String(36), nullable=False, server_default=""),
        sa.Column("answer_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_kb_messages_conversation_id", "kb_messages", ["conversation_id"])
    op.create_index(
        "ix_kb_messages_conversation_created",
        "kb_messages",
        ["conversation_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_table("kb_messages")
    op.drop_table("kb_conversations")
