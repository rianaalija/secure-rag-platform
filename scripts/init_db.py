"""Create the database schema (pgvector extension + table + index).

Usage (after `docker compose up -d`):
    python -m scripts.init_db
"""

from app.config import get_settings
from app import db


def main() -> None:
    settings = get_settings()
    db.init_schema(settings)
    # Not the whole URL: it contains the password.
    params = db.connection_params(settings.database_url)
    print(f"Schema ready on {params['host']}:{params['port']}/{params['database']}")


if __name__ == "__main__":
    main()
