"""Per-account login throttling, shared across Cloud Run instances via Firestore.

Each login attempt for an email is counted BEFORE the password is checked,
with an atomic increment, so a burst of parallel guesses cannot all slip
through while the counter is still zero. More than MAX_ATTEMPTS attempts
inside WINDOW locks that email for LOCKOUT; a successful login clears it.

Unknown emails are counted exactly like real ones, so a 429 never reveals
whether an account exists.

Trade-off: anyone who knows an admin's email can keep that account locked
by sending wrong passwords. LOCKOUT is kept short (15 minutes) to bound it.
"""
import datetime
import hashlib
from typing import Optional, Tuple

from google.cloud import firestore

MAX_ATTEMPTS = 5
WINDOW = datetime.timedelta(minutes=15)
LOCKOUT = datetime.timedelta(minutes=15)
COLLECTION = "login_attempts"


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _parse(value) -> Optional[datetime.datetime]:
    if not value:
        return None
    try:
        return datetime.datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _doc(db, email: str):
    # Hash the address: document IDs stay short and safe, and the collection
    # does not hold a readable list of who tried to log in.
    key = hashlib.sha256(email.strip().lower().encode()).hexdigest()
    return db.collection(COLLECTION).document(key)


def reserve_attempt(db, email: str) -> Tuple[bool, int]:
    """Count one attempt. Returns (allowed, retry_after_seconds)."""
    ref = _doc(db, email)
    now = _now()
    data = ref.get().to_dict() or {}

    locked_until = _parse(data.get("locked_until"))
    if locked_until and locked_until > now:
        return False, max(1, int((locked_until - now).total_seconds()))

    window_start = _parse(data.get("window_start"))
    if not window_start or now - window_start > WINDOW or locked_until:
        # New window (or a lock that has expired): start counting afresh.
        ref.set({"attempts": 0, "window_start": now.isoformat(), "locked_until": None})

    ref.set({"attempts": firestore.Increment(1), "last_attempt": now.isoformat()}, merge=True)
    attempts = int((ref.get().to_dict() or {}).get("attempts") or 0)
    if attempts > MAX_ATTEMPTS:
        until = now + LOCKOUT
        ref.set({"locked_until": until.isoformat()}, merge=True)
        return False, int(LOCKOUT.total_seconds())
    return True, 0


def clear(db, email: str) -> None:
    """Forget the counter after a successful login."""
    _doc(db, email).delete()
