import time

from sqlalchemy.exc import OperationalError

from backend.db.base import Base
from backend.db.session import engine
from backend.db import models  # noqa: F401


def init_db(retries: int = 10, delay_seconds: int = 3) -> None:
    # Retry evita falha de startup quando o PostgreSQL ainda esta subindo.
    last_error: OperationalError | None = None
    for _ in range(retries):
        try:
            Base.metadata.create_all(bind=engine)
            return
        except OperationalError as exc:
            last_error = exc
            time.sleep(delay_seconds)

    if last_error is not None:
        raise last_error
