


"""SQLite storage for customers, conversations, messages, and leads."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.conversation.models import (
    Customer,
    Conversation,
    Message,
    LeadProfile,
)


# Store the database inside src/conversation/data/.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "conversations.db"


def _serialize_datetime(value: datetime) -> str:
    """Convert a datetime object into an ISO-formatted string."""
    return value.isoformat()


def _parse_datetime(value: str) -> datetime:
    """Convert an ISO-formatted string into a datetime object."""
    return datetime.fromisoformat(value)


def _current_time() -> datetime:
    """Return the current timezone-aware UTC time."""
    return datetime.now(timezone.utc)


class ConversationStorage:
    """Manage persistent conversation data using SQLite."""

    def __init__(
        self,
        database_path: str | Path | None = None,
    ) -> None:
        self.database_path = (
            Path(database_path)
            if database_path is not None
            else DATABASE_PATH
        )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize_database()

    def _connect(self) -> sqlite3.Connection:
        """Open a connection with foreign-key checks enabled."""
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    # ---------------------------------------------------------
    # Database initialization
    # ---------------------------------------------------------

    def initialize_database(self) -> None:
        """Create the required tables if they do not exist."""

        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY,
                    channel TEXT,
                    external_id TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE (channel, external_id)
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    context_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,

                    FOREIGN KEY (customer_id)
                        REFERENCES customers(customer_id)
                        ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS
                    idx_conversations_customer
                ON conversations(customer_id);

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,

                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS leads (
                    lead_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL UNIQUE,
                    business_type TEXT,
                    interested_products_json TEXT NOT NULL DEFAULT '[]',
                    branch_count INTEGER,
                    warehouse_count INTEGER,
                    needs_json TEXT NOT NULL DEFAULT '[]',
                    pending_question TEXT,
                    status TEXT NOT NULL DEFAULT 'in_progress',
                    notes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,

                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE,

                    CHECK (branch_count IS NULL OR branch_count >= 0),
                    CHECK (warehouse_count IS NULL OR warehouse_count >= 0)
                );
                """
            )

    def health_check(self) -> bool:
        """Return whether the database connection works."""
        with self._connect() as connection:
            result = connection.execute("SELECT 1").fetchone()
            return result is not None and result[0] == 1

    # ---------------------------------------------------------
    # Customer operations
    # ---------------------------------------------------------

    def create_customer(self, customer: Customer) -> Customer:
        """Save a new customer and return the saved customer."""

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO customers (
                    customer_id,
                    channel,
                    external_id,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    customer.customer_id,
                    customer.channel,
                    customer.external_id,
                    _serialize_datetime(customer.created_at),
                ),
            )

        return customer

    def get_customer(self, customer_id: str) -> Customer | None:
        """Retrieve a customer by ID."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM customers
                WHERE customer_id = ?
                """,
                (customer_id,),
            ).fetchone()

        if row is None:
            return None

        return Customer(
            customer_id=row["customer_id"],
            channel=row["channel"],
            external_id=row["external_id"],
            created_at=_parse_datetime(row["created_at"]),
        )

    # ---------------------------------------------------------
    # Conversation operations
    # ---------------------------------------------------------

    def create_conversation(
        self,
        conversation: Conversation,
    ) -> Conversation:
        """Save a new conversation belonging to an existing customer."""

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversations (
                    conversation_id,
                    customer_id,
                    channel,
                    status,
                    context_json,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation.conversation_id,
                    conversation.customer_id,
                    conversation.channel,
                    conversation.status,
                    json.dumps(
                        conversation.context,
                        ensure_ascii=False,
                    ),
                    _serialize_datetime(conversation.created_at),
                    _serialize_datetime(conversation.updated_at),
                ),
            )

        return conversation

    def get_conversation(
        self,
        conversation_id: str,
    ) -> Conversation | None:
        """Retrieve a conversation by ID."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

        if row is None:
            return None

        return Conversation(
            conversation_id=row["conversation_id"],
            customer_id=row["customer_id"],
            channel=row["channel"],
            status=row["status"],
            context=json.loads(row["context_json"]),
            created_at=_parse_datetime(row["created_at"]),
            updated_at=_parse_datetime(row["updated_at"]),
        )

    def update_context(
        self,
        conversation_id: str,
        context_updates: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge new values into the existing conversation context."""

        if not isinstance(context_updates, dict):
            raise TypeError("context_updates must be a dictionary.")

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT context_json
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

            if row is None:
                raise ValueError(
                    f"Conversation {conversation_id!r} was not found."
                )

            current_context = json.loads(row["context_json"])
            current_context.update(context_updates)

            connection.execute(
                """
                UPDATE conversations
                SET context_json = ?,
                    updated_at = ?
                WHERE conversation_id = ?
                """,
                (
                    json.dumps(
                        current_context,
                        ensure_ascii=False,
                    ),
                    _serialize_datetime(_current_time()),
                    conversation_id,
                ),
            )

        return current_context

    def update_conversation_status(
        self,
        conversation_id: str,
        status: str,
    ) -> None:
        """Update the status of a conversation."""

        allowed_statuses = {
            "active",
            "closed",
            "handed_off",
        }

        if status not in allowed_statuses:
            raise ValueError(
                f"Status must be one of {sorted(allowed_statuses)}."
            )

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE conversations
                SET status = ?,
                    updated_at = ?
                WHERE conversation_id = ?
                """,
                (
                    status,
                    _serialize_datetime(_current_time()),
                    conversation_id,
                ),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Conversation {conversation_id!r} was not found."
                )

    # ---------------------------------------------------------
    # Message operations
    # ---------------------------------------------------------

    def add_message(self, message: Message) -> Message:
        """Save a user, assistant, or system message."""

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    metadata_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    message.message_id,
                    message.conversation_id,
                    message.role,
                    message.content,
                    json.dumps(
                        message.metadata,
                        ensure_ascii=False,
                    ),
                    _serialize_datetime(message.created_at),
                ),
            )

            connection.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE conversation_id = ?
                """,
                (
                    _serialize_datetime(_current_time()),
                    message.conversation_id,
                ),
            )

        return message

    def get_messages(
        self,
        conversation_id: str,
    ) -> list[Message]:
        """Retrieve all messages in chronological order."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()

        return [
            Message(
                message_id=row["message_id"],
                conversation_id=row["conversation_id"],
                role=row["role"],
                content=row["content"],
                metadata=json.loads(row["metadata_json"]),
                created_at=_parse_datetime(row["created_at"]),
            )
            for row in rows
        ]

    # ---------------------------------------------------------
    # Lead profile operations
    # ---------------------------------------------------------

    def save_lead(self, lead: LeadProfile) -> LeadProfile:
        """Create or update the lead profile for a conversation."""

        now = _current_time()

        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT lead_id, created_at
                FROM leads
                WHERE conversation_id = ?
                """,
                (lead.conversation_id,),
            ).fetchone()

            if existing is None:
                connection.execute(
                    """
                    INSERT INTO leads (
                        lead_id,
                        conversation_id,
                        business_type,
                        interested_products_json,
                        branch_count,
                        warehouse_count,
                        needs_json,
                        pending_question,
                        status,
                        notes,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lead.lead_id,
                        lead.conversation_id,
                        lead.business_type,
                        json.dumps(
                            lead.interested_products,
                            ensure_ascii=False,
                        ),
                        lead.branch_count,
                        lead.warehouse_count,
                        json.dumps(
                            lead.needs,
                            ensure_ascii=False,
                        ),
                        lead.pending_question,
                        lead.status,
                        lead.notes,
                        _serialize_datetime(lead.created_at),
                        _serialize_datetime(now),
                    ),
                )
                lead.updated_at = now

            else:
                # Preserve the original ID and creation timestamp.
                lead.lead_id = existing["lead_id"]
                lead.created_at = _parse_datetime(
                    existing["created_at"]
                )
                lead.updated_at = now

                connection.execute(
                    """
                    UPDATE leads
                    SET business_type = ?,
                        interested_products_json = ?,
                        branch_count = ?,
                        warehouse_count = ?,
                        needs_json = ?,
                        pending_question = ?,
                        status = ?,
                        notes = ?,
                        updated_at = ?
                    WHERE conversation_id = ?
                    """,
                    (
                        lead.business_type,
                        json.dumps(
                            lead.interested_products,
                            ensure_ascii=False,
                        ),
                        lead.branch_count,
                        lead.warehouse_count,
                        json.dumps(
                            lead.needs,
                            ensure_ascii=False,
                        ),
                        lead.pending_question,
                        lead.status,
                        lead.notes,
                        _serialize_datetime(now),
                        lead.conversation_id,
                    ),
                )

        return lead

    def get_lead(
        self,
        conversation_id: str,
    ) -> LeadProfile | None:
        """Retrieve the lead profile for a conversation."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM leads
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

        if row is None:
            return None

        return LeadProfile(
            lead_id=row["lead_id"],
            conversation_id=row["conversation_id"],
            business_type=row["business_type"],
            interested_products=json.loads(
                row["interested_products_json"]
            ),
            branch_count=row["branch_count"],
            warehouse_count=row["warehouse_count"],
            needs=json.loads(row["needs_json"]),
            pending_question=row["pending_question"],
            status=row["status"],
            notes=row["notes"],
            created_at=_parse_datetime(row["created_at"]),
            updated_at=_parse_datetime(row["updated_at"]),
        )

    def update_lead_fields(
        self,
        conversation_id: str,
        **fields: Any,
    ) -> LeadProfile:
        """Update selected fields of an existing lead profile."""

        allowed_fields = {
            "business_type",
            "interested_products",
            "branch_count",
            "warehouse_count",
            "needs",
            "pending_question",
            "status",
            "notes",
        }

        if not fields:
            raise ValueError("Provide at least one field to update.")

        invalid_fields = set(fields) - allowed_fields
        if invalid_fields:
            raise ValueError(
                f"Unsupported lead fields: {sorted(invalid_fields)}"
            )

        lead = self.get_lead(conversation_id)

        if lead is None:
            raise ValueError(
                f"No lead profile found for conversation "
                f"{conversation_id!r}. Create it with save_lead() first."
            )

        for name, value in fields.items():
            if name in {"interested_products", "needs"}:
                if not isinstance(value, list) or not all(
                    isinstance(item, str) for item in value
                ):
                    raise TypeError(
                        f"{name} must be a list of strings."
                    )

            elif name in {"branch_count", "warehouse_count"}:
                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise ValueError(
                        f"{name} must be a non-negative integer or None."
                    )

            elif name == "status":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        "status must be a non-empty string."
                    )

            elif name in {
                "business_type",
                "pending_question",
                "notes",
            }:
                if value is not None and not isinstance(value, str):
                    raise TypeError(
                        f"{name} must be a string or None."
                    )

            setattr(lead, name, value)

        return self.save_lead(lead)
