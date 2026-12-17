"""Create a user and print their API key (shown ONCE).

Usage (after `docker compose up -d`):
    python -m scripts.create_api_key alice
"""

import sys

from app import db
from app.auth import generate_api_key, hash_api_key
from app.config import get_settings

UNIQUE_VIOLATION = "23505"


def main() -> int:
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        print("Usage: python -m scripts.create_api_key <username>")
        return 2
    username = sys.argv[1].strip()

    settings = get_settings()
    db.init_schema(settings)

    key = generate_api_key()
    try:
        db.create_user(settings, username, hash_api_key(key))
    except Exception as exc:
        # pg8000 puts the SQLSTATE in the error dict, key "C".
        if exc.args and isinstance(exc.args[0], dict) and exc.args[0].get("C") == UNIQUE_VIOLATION:
            print(f"User {username!r} already exists.")
            return 1
        raise

    print(f"User {username!r} created.")
    print(f"API key: {key}")
    print("Save it now: only its hash is stored, so it cannot be shown again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
