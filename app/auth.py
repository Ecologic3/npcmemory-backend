"""Header based auth: X-License-Key (pro_hosted) or X-Owner-Key (lite/pro_byo)."""
from __future__ import annotations

import secrets
from dataclasses import dataclass

from fastapi import HTTPException

from .config import Settings
from .store import Store, hash_key


def is_dev_key(license_key: str | None, settings: Settings) -> bool:
    """Constant-time dev key check that also works for non-ASCII header junk."""
    if not license_key or not settings.dev_license_key:
        return False
    return secrets.compare_digest(license_key.encode("utf-8"),
                                  settings.dev_license_key.encode("utf-8"))


@dataclass(frozen=True)
class Auth:
    kind: str                 # "dev" | "license" | "owner"
    tier: str                 # "pro_hosted" | "lite"
    license_hash: str | None
    owner_key: str | None     # never log this
    rate_key: str
    metered: bool


def resolve_auth(license_key: str | None, owner_key: str | None,
                 settings: Settings, store: Store) -> Auth:
    if license_key and owner_key:
        raise HTTPException(400, "send either X-License-Key or X-Owner-Key, not both")
    if not license_key and not owner_key:
        raise HTTPException(401, "missing credentials")

    if license_key:
        if is_dev_key(license_key, settings):
            return Auth(kind="dev", tier="pro_hosted", license_hash=None, owner_key=None,
                        rate_key="dev", metered=False)
        h = hash_key(license_key)
        state = store.license_state(h, settings.lines_limit_default)
        if state is None or state["tier"] != "pro_hosted":
            raise HTTPException(401, "invalid license key")
        return Auth(kind="license", tier="pro_hosted", license_hash=h, owner_key=None,
                    rate_key=h, metered=True)

    k = owner_key.strip()
    if not (10 <= len(k) <= 200) or not all(33 <= ord(c) <= 126 for c in k):
        raise HTTPException(401, "invalid owner key")
    return Auth(kind="owner", tier="lite", license_hash=None, owner_key=k,
                rate_key="owner:" + hash_key(k)[:16], metered=False)
