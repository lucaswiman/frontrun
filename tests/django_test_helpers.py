"""Opt-in Django integration-test setup.

This module is imported only by Django integration tests and has no Django
imports at module load time; it must not be imported from global conftest.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import unquote, urlparse

import pytest


def _django_db_config(db_name: str) -> dict[str, Any]:
    """Build Django's default Postgres config, honoring ``DATABASE_URL`` when set."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        return {"ENGINE": "django.db.backends.postgresql", "NAME": db_name}
    parsed = urlparse(url)
    cfg: dict[str, Any] = {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": unquote(parsed.path.lstrip("/")) or db_name,
    }
    if parsed.username:
        cfg["USER"] = unquote(parsed.username)
    if parsed.password:
        cfg["PASSWORD"] = unquote(parsed.password)
    if parsed.hostname:
        cfg["HOST"] = parsed.hostname
    if parsed.port is not None:
        cfg["PORT"] = str(parsed.port)
    return cfg


def configure_django(django, settings, db_name: str) -> None:
    """Configure Django for a module without importing Django eagerly."""
    if not settings.configured:
        settings.configure(
            DATABASES={"default": _django_db_config(db_name)},
            INSTALLED_APPS=["django.contrib.contenttypes", "django.contrib.auth"],
            DEFAULT_AUTO_FIELD="django.db.models.BigAutoField",
        )
        django.setup()


def _require_safe_test_db(db_name: str) -> None:
    """Refuse destructive table drops on databases that do not look like dedicated test DBs."""
    if os.environ.get("FRONTRUN_ALLOW_DESTRUCTIVE_DB") == "1":
        return
    if "test" in db_name.lower():
        return
    raise RuntimeError(
        f"Refusing to DROP Django tables in database {db_name!r} because it does not look like a "
        "dedicated test database (unset DATABASE_URL, point it at a database whose name contains "
        "'test', or set FRONTRUN_ALLOW_DESTRUCTIVE_DB=1)."
    )


@pytest.fixture(scope="module", name="_pg_available")
def _pg_available_fixture():
    """Ensure Postgres is available and own setup/teardown of Django tables."""
    from django.conf import settings
    from django.contrib.auth import get_user_model
    from django.db import connection

    db_name = settings.DATABASES["default"]["NAME"]
    _require_safe_test_db(str(db_name))
    try:
        connection.ensure_connection()
    except Exception:
        pytest.skip(f"PostgreSQL not available at {db_name}")

    tables = [
        "auth_user_groups",
        "auth_user_user_permissions",
        "auth_user",
        "auth_group_permissions",
        "auth_group",
        "auth_permission",
        "django_content_type",
    ]
    with connection.cursor() as cur:
        for table in tables:
            cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    with connection.schema_editor() as editor:
        from django.contrib.auth.models import Group, Permission
        from django.contrib.contenttypes.models import ContentType

        editor.create_model(ContentType)
        editor.create_model(Permission)
        editor.create_model(Group)
        editor.create_model(get_user_model())
    try:
        yield
    finally:
        with connection.cursor() as cur:
            for table in tables:
                cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
