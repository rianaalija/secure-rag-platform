"""Create a user and print their API key (shown ONCE).

Usage (after `docker compose up -d`):
    python -m scripts.create_api_key alice
"""

import sys

from pg8000.native import DatabaseError

from app import db
from app.auth import generate_api_key, hash_api_key
from app.config import get_settings
from app.logging_config import audit, configure_logging

UNIQUE_VIOLATION = "23505"


def main() -> int:
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        print("Usage: python -m scripts.create_api_key <username>")
        return 2
    username = sys.argv[1].strip()

    configure_logging()
    settings = get_settings()
    db.init_schema(settings)

    key = generate_api_key()
    try:
        user_id = db.create_user(settings, username, hash_api_key(key))
    except DatabaseError as exc:
        if db.sqlstate(exc) == UNIQUE_VIOLATION:
            print(f"User {username!r} already exists.")
            return 1
        raise
    audit("user_created", user_id=user_id)

    print(f"User {username!r} created.")
    print(f"API key: {key}")
    print("Save it now: only its hash is stored, so it cannot be shown again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
