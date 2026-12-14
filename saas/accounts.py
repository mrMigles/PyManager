"""Single-writer SQLite accounts, entitlements and UTC container-time ledger."""
import hashlib
import secrets
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

DAY = 86400


class Problem(Exception):
    """Safe message for both HTTP and Telegram clients."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Plan:
    slots: int
    cpu: float
    memory_mib: int
    seconds: int | None
    stars: int


SESSION_SECONDS = 30 * 86400
SESSIONS_PER_USER = 5


def digest(token: str) -> str:
    """Compute the lookup key for a random bearer secret."""
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    """All transactions are synchronous and never span an await."""

    def __init__(self, root: Path, full: set[int], prices: tuple[int, int], pilot: set[int] | None = None,
                 *, preview: bool = False):
        if not preview:
            root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.full = full
        self.pilot = pilot
        self.tickets = {}
        if not 0 < prices[0] < prices[1] <= 10000:
            raise ValueError("Set increasing positive Stars prices up to 10000")
        self.plans = {
            "free": Plan(1, 0.25, 256, 3 * 3600, 0),
            "pro": Plan(10, 0.5, 512, None, prices[0]),
            "scale": Plan(20, 1, 1024, None, prices[1]),
            "full": Plan(50, 1, 1024, None, 0),
        }
        path = root / "service.sqlite"
        db = self.db = sqlite3.connect(":memory:" if preview else path)
        if preview and path.exists():
            source = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                source.backup(db)
            finally:
                source.close()
        db.row_factory = sqlite3.Row
        db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS users(
                uid INTEGER PRIMARY KEY, token TEXT UNIQUE,
                tier TEXT DEFAULT 'free', expires INTEGER DEFAULT 0,
                day INTEGER DEFAULT 0, used REAL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS apps(
                slot INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE, uid INTEGER REFERENCES users, name TEXT,
                spec TEXT, started REAL, tier TEXT,
                state TEXT DEFAULT 'stopped', UNIQUE(uid,name));
            CREATE TABLE IF NOT EXISTS legacy_imports(
                legacy_id TEXT PRIMARY KEY, app_id TEXT UNIQUE REFERENCES apps(id) ON DELETE CASCADE,
                fingerprint TEXT NOT NULL, autostart INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS databases(
                app_id TEXT PRIMARY KEY REFERENCES apps(id) ON DELETE CASCADE,
                db_name TEXT NOT NULL, username TEXT NOT NULL, password TEXT NOT NULL,
                owned INTEGER NOT NULL DEFAULT 1);
            CREATE TABLE IF NOT EXISTS revisions(
                app_id TEXT REFERENCES apps(id) ON DELETE CASCADE, revision TEXT NOT NULL,
                created REAL NOT NULL, entry TEXT, note TEXT, PRIMARY KEY(app_id, revision));
            CREATE TABLE IF NOT EXISTS sessions(
                digest TEXT PRIMARY KEY, uid INTEGER NOT NULL REFERENCES users, expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS invoices(
                payload TEXT PRIMARY KEY, uid INTEGER REFERENCES users,
                tier TEXT, amount INTEGER, created INTEGER,
                approved INTEGER DEFAULT 0, charge TEXT UNIQUE);
        """)

    def allowed(self, uid: int) -> bool:
        """Optionally limit sign-ups and API access during a private pilot."""
        return not self.pilot or uid in self.pilot or uid in self.full

    def register(self, uid: int) -> None:
        """Create a cabinet on first private interaction."""
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO users(uid) VALUES(?)", (uid,))

    def ticket(self, uid: int, now: float) -> str:
        """Issue one short-lived sign-in link per Telegram user."""
        self.tickets = {k: v for k, v in self.tickets.items() if v[1] > now and v[0] != uid}
        token = secrets.token_urlsafe(32)
        self.tickets[digest(token)] = (uid, now + 120)
        return token

    def exchange(self, ticket: str, now: float) -> str:
        """Exchange a single-use ticket for a 30-day browser session stored in SQLite."""
        uid, expires = self.tickets.pop(digest(ticket), (None, 0))
        if not uid or expires <= now or not self.allowed(uid):
            raise Problem("Sign-in link expired. Press Web dashboard in the bot again.", 401)
        secret = secrets.token_urlsafe(32)
        with self.db:
            self.db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
            self.db.execute("INSERT INTO sessions(digest, uid, expires) VALUES(?,?,?)",
                            (digest(secret), uid, now + SESSION_SECONDS))
            # Several devices may stay signed in; drop the oldest beyond the limit.
            self.db.execute("DELETE FROM sessions WHERE uid=? AND digest NOT IN (SELECT digest FROM sessions "
                            "WHERE uid=? ORDER BY expires DESC LIMIT ?)", (uid, uid, SESSIONS_PER_USER))
        return secret

    def end_session(self, secret: str) -> None:
        """Sign one browser out."""
        with self.db:
            self.db.execute("DELETE FROM sessions WHERE digest=?", (digest(secret),))

    def rotate(self, uid: int, revoke: bool = False) -> str:
        """Replace the sole API secret, invalidating any old value and all browser sessions."""
        self.tickets = {k: v for k, v in self.tickets.items() if v[0] != uid}
        token = secrets.token_urlsafe(32)
        with self.db:
            self.db.execute("DELETE FROM sessions WHERE uid=?", (uid,))
            self.db.execute("UPDATE users SET token=? WHERE uid=?",
                            (None if revoke else digest(token), uid))
        return "" if revoke else token

    def authenticate(self, header: str, now: float | None = None) -> int:
        """Resolve identity exclusively from a bearer credential or session secret."""
        scheme, _, token = header.partition(" ")
        if scheme.lower() == "bearer" and token and now is not None:
            session = self.db.execute("SELECT uid FROM sessions WHERE digest=? AND expires>?",
                                      (digest(token), now)).fetchone()
            if session and self.allowed(session[0]):
                return session[0]
        row = self.db.execute("SELECT uid FROM users WHERE token=?", (digest(token),)).fetchone()
        if scheme.lower() != "bearer" or not row or not self.allowed(row[0]):
            raise Problem("Invalid bearer token", 401)
        return row[0]

    def user(self, uid: int) -> sqlite3.Row:
        """Read an existing cabinet."""
        return self.db.execute("SELECT * FROM users WHERE uid=?", (uid,)).fetchone()

    def tier(self, uid: int, now: float) -> str:
        """Resolve grants without ever granting cross-tenant privileges."""
        if uid in self.full:
            return "full"
        user = self.user(uid)
        return user["tier"] if user["expires"] > now else "free"

    def apps(self, uid: int) -> list[sqlite3.Row]:
        """Return apps in stable slot order."""
        return self.db.execute("SELECT * FROM apps WHERE uid=? ORDER BY rowid", (uid,)).fetchall()

    def app(self, uid: int, key: str) -> sqlite3.Row:
        """Do not reveal whether another tenant owns a requested ID."""
        row = self.db.execute("SELECT * FROM apps WHERE uid=? AND id=?", (uid, key)).fetchone()
        if not row:
            raise Problem("App not found", 404)
        return row

    def usage(self, uid: int, now: float, closing: sqlite3.Row | None = None) -> float:
        """Sum free runtime since UTC midnight, including concurrent reservations."""
        day = int(now // DAY)
        user = self.user(uid)
        used = user["used"] if user["day"] == day else 0
        for app in [closing] if closing is not None else self.apps(uid):
            if app["started"] is not None and app["tier"] == "free":
                used += max(0, now - max(day * DAY, app["started"]))
        return used

    def close_run(self, app: sqlite3.Row, now: float, state: str) -> None:
        """Settle once after Docker confirms the container is no longer running."""
        uid = app["uid"]
        with self.db:
            used = self.usage(uid, now, app)
            self.db.execute("UPDATE users SET used=?,day=? WHERE uid=?", (used, int(now // DAY), uid))
            self.db.execute("UPDATE apps SET started=NULL,tier=NULL,state=? WHERE id=?", (state, app["id"]))

    def profile(self, uid: int, now: float) -> dict:
        """Describe current entitlements and shared budget."""
        tier = self.tier(uid, now)
        plan = self.plans[tier]
        used = self.usage(uid, now)
        return dict(uid=uid, tier=tier, expires=self.user(uid)["expires"], **asdict(plan),
                    free_used_seconds=int(used),
                    remaining_seconds=None if plan.seconds is None else max(0, int(plan.seconds - used)))

    def invoice(self, uid: int, tier: str, now: int) -> str:
        """Bind a one-time 30-day pass to the buyer, tier and quoted price."""
        if tier not in ("pro", "scale") or self.tier(uid, now) not in ("free", tier):
            raise Problem("Renew your current plan or wait for expiry")
        payload = secrets.token_urlsafe(24)
        with self.db:
            self.db.execute("INSERT INTO invoices(payload,uid,tier,amount,created) VALUES(?,?,?,?,?)",
                            (payload, uid, tier, self.plans[tier].stars, now))
        return payload

    def payment(self, uid: int, payload: str, currency: str, amount: int,
                now: int, charge: str | None = None) -> bool:
        """Approve checkout or atomically credit a Telegram successful_payment once."""
        with self.db:
            row = self.db.execute("SELECT * FROM invoices WHERE payload=? AND uid=?", (payload, uid)).fetchone()
            if not row or currency != "XTR" or row["amount"] != amount:
                raise Problem("Invalid payment details")
            if row["charge"]:
                if charge == row["charge"]:
                    return False
                raise Problem("Invoice already paid")
            tier = row["tier"]
            if charge is None:
                pending = self.db.execute(
                    "SELECT 1 FROM invoices WHERE uid=? AND approved>? AND charge IS NULL",
                    (uid, now - 900)).fetchone()
                if (pending or now - row["created"] > 900 or amount != self.plans[tier].stars
                        or self.tier(uid, now) not in ("free", tier)):
                    raise Problem("Checkout pending or expired. Request a new invoice later.")
                self.db.execute("UPDATE invoices SET approved=? WHERE payload=?", (now, payload))
                return True
            if not charge or not row["approved"] or self.db.execute(
                    "SELECT 1 FROM invoices WHERE charge=?", (charge,)).fetchone():
                raise Problem("Unverified charge")
            user = self.user(uid)
            if user["expires"] > now and user["tier"] != tier:
                raise Problem("Conflicting payment. Contact /paysupport")
            self.db.execute("UPDATE invoices SET charge=? WHERE payload=?", (charge, payload))
            self.db.execute("UPDATE users SET tier=?,expires=? WHERE uid=?",
                            (tier, max(now, user["expires"]) + 30 * DAY, uid))
            return True
