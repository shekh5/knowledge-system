"""Persisted chat threads.

Conversations exist so a follow-up like "and what about Q4?" has something to resolve
against, and so reopening the browser does not throw the thread away.

Assistant turns store their full ``AnswerResult`` as JSON. A reloaded conversation must
render with its citations intact -- re-deriving them would mean re-running the model
against a corpus that may have changed since, which would quietly rewrite history.
"""

from __future__ import annotations

import json

from sqlalchemy import select

from .config import settings
from .db import Conversation, Message, db_session
from .schemas import AnswerResult


def create(collection_id: str, title: str = "") -> dict:
    with db_session() as session:
        conversation = Conversation(
            collection_id=collection_id,
            title=(title or "New conversation")[:200],
        )
        session.add(conversation)
        session.flush()
        return _summary(conversation, 0)


def list_for_collection(collection_id: str, limit: int = 100) -> list[dict]:
    with db_session() as session:
        rows = session.scalars(
            select(Conversation)
            .where(Conversation.collection_id == collection_id)
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
        ).all()
        return [_summary(row, len(row.messages)) for row in rows]


def get(conversation_id: str) -> dict | None:
    """Full thread, with each assistant turn's stored answer payload."""
    with db_session() as session:
        conversation = session.get(Conversation, conversation_id)
        if not conversation:
            return None
        messages = []
        for message in conversation.messages:
            entry = {
                "id": message.id,
                "role": message.role,
                "content": message.content,
                "created_at": message.created_at.isoformat(),
            }
            if message.answer_json:
                try:
                    entry["answer"] = json.loads(message.answer_json)
                except json.JSONDecodeError:
                    pass
            messages.append(entry)
        return {
            **_summary(conversation, len(messages)),
            "messages": messages,
        }


def delete(conversation_id: str) -> bool:
    with db_session() as session:
        conversation = session.get(Conversation, conversation_id)
        if not conversation:
            return False
        session.delete(conversation)
        return True


def history_for(conversation_id: str | None) -> list[dict]:
    """Recent turns in the shape the condense prompt expects.

    Only the assistant's prose is kept, not its claims or evidence -- the condense step
    needs enough context to resolve a pronoun, and feeding it citation machinery would
    crowd a small model's context for no benefit.
    """
    if not conversation_id:
        return []
    with db_session() as session:
        conversation = session.get(Conversation, conversation_id)
        if not conversation:
            return []
        turns = [
            {"role": message.role, "content": message.content}
            for message in conversation.messages
            if message.content
        ]
        return turns[-settings.history_turns :]


def append_turn(
    conversation_id: str | None,
    question: str,
    result: AnswerResult,
) -> None:
    """Record one question and its answer. Never raises into the request path."""
    if not conversation_id:
        return
    try:
        with db_session() as session:
            conversation = session.get(Conversation, conversation_id)
            if not conversation:
                return
            session.add(
                Message(conversation_id=conversation_id, role="user", content=question)
            )
            session.add(
                Message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=result.answer,
                    request_id=result.request_id,
                    answer_json=result.model_dump_json(),
                )
            )
            # The first question names the thread, so the sidebar is scannable
            # without spending a model call on titling.
            if conversation.title in ("", "New conversation"):
                conversation.title = question.strip()[:60] or "New conversation"
    except Exception:  # pragma: no cover - persistence must not break answering
        import logging

        logging.getLogger("knowledge.conversations").warning(
            "could not persist turn for %s", conversation_id
        )


def _summary(conversation: Conversation, message_count: int) -> dict:
    return {
        "conversation_id": conversation.id,
        "collection_id": conversation.collection_id,
        "title": conversation.title,
        "messages": message_count,
        "created_at": conversation.created_at.isoformat(),
        "updated_at": conversation.updated_at.isoformat(),
    }
