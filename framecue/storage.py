import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import secrets
import sqlite3
from threading import RLock

from .errors import FrameCueError, MissingAsset
from .raster import decode_image, encode_png, image_digest

ASSET_KEY = re.compile(r"^[0-9a-f]{64}$")
OBSERVATION_KEY = re.compile(r"^[0-9a-f]{24}$")
MAX_NOTE_BYTES = 4000
MAX_RECORD_BYTES = 2_000_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    file_name TEXT NOT NULL,
    format TEXT NOT NULL,
    source_mode TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    byte_count INTEGER NOT NULL,
    document TEXT NOT NULL,
    added TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    tool TEXT NOT NULL,
    title TEXT NOT NULL,
    note TEXT NOT NULL,
    document TEXT NOT NULL,
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS observations_by_asset ON observations(asset_id, updated DESC);
CREATE TABLE IF NOT EXISTS defaults (
    asset_id TEXT PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    settings TEXT NOT NULL,
    modified TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS adoptions (
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    tool TEXT NOT NULL,
    observation_id TEXT NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    confirmed TEXT NOT NULL,
    PRIMARY KEY(asset_id, tool)
);
"""


def clock():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_text(value, label, limit, default=""):
    if value is None:
        return default
    if not isinstance(value, str):
        raise FrameCueError(f"{label} must be text.")
    normalized = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if "\0" in normalized:
        raise FrameCueError(f"{label} contains a zero character.")
    if len(normalized.encode("utf-8")) > limit:
        raise FrameCueError(f"{label} is longer than {limit} bytes.")
    return normalized or default


def base_filename(value):
    filepath = str(value or "original.png").replace("\\", "/")
    name = filepath.rsplit("/", 1)[-1]
    return validate_text(name, "File name", 220, "original.png")


def _valid_asset_key(asset_id):
    if not isinstance(asset_id, str) or not ASSET_KEY.fullmatch(asset_id):
        raise MissingAsset("Original identifier is invalid.")
    return asset_id


def _valid_observation_key(observation_id):
    if not isinstance(observation_id, str) or not OBSERVATION_KEY.fullmatch(observation_id):
        raise FrameCueError("Saved reading identifier is invalid.", 404)
    return observation_id


@dataclass(frozen=True)
class Asset:
    key: str
    title: str
    filename: str
    format: str
    mode: str
    width: int
    height: int
    byte_count: int
    added: str
    metadata: dict

    @classmethod
    def from_row(cls, row):
        return cls(
            row["id"],
            row["title"],
            row["file_name"],
            row["format"],
            row["source_mode"],
            row["width"],
            row["height"],
            row["byte_count"],
            row["added"],
            json.loads(row["document"]),
        )

    def dump(self):
        return {
            "id": self.key,
            "title": self.title,
            "filename": self.filename,
            "format": self.format,
            "mode": self.mode,
            "width": self.width,
            "height": self.height,
            "bytes": self.byte_count,
            "added": self.added,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class Observation:
    key: str
    asset: str
    tool: str
    title: str
    note: str
    created: str
    updated: str
    version: int
    document: dict
    adopted: bool

    @classmethod
    def from_row(cls, row):
        return cls(
            row["id"],
            row["asset_id"],
            row["tool"],
            row["title"],
            row["note"],
            row["created"],
            row["updated"],
            row["version"],
            json.loads(row["document"]),
            bool(row["adopted"]),
        )

    def dump(self, summary=False):
        result = {
            "id": self.key,
            "asset": self.asset,
            "tool": self.tool,
            "title": self.title,
            "note": self.note,
            "created": self.created,
            "updated": self.updated,
            "version": self.version,
            "adopted": self.adopted,
        }
        if not summary:
            result["document"] = self.document
        return result


class Workspace:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "workspace.sqlite3"
        self._object_lock = RLock()
        self._initialize()

    @contextlib.contextmanager
    def _connect(self, write=False):
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    def _initialize(self):
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def _paths(self, asset_id, create=False):
        identity = _valid_asset_key(asset_id)
        prefix = self.objects / identity[:2]
        if create:
            prefix.mkdir(exist_ok=True)
        return prefix / f"{identity}.source", prefix / f"{identity}.png"

    @staticmethod
    def _write_if_absent(path, data):
        if path.is_file():
            return
        temporary = path.with_name(f"{path.name}.{secrets.token_hex(6)}.tmp")
        try:
            with open(temporary, "xb") as stream:
                stream.write(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def add_asset(self, raw, name, title=None, metadata=None):
        name = base_filename(name)
        title = validate_text(title, "Original title", 240, Path(name).stem)
        identity = image_digest(raw)
        image, description = decode_image(raw)
        source, normalized = self._paths(identity, create=True)
        with self._object_lock:
            self._write_if_absent(source, raw)
            if not normalized.exists():
                self._write_if_absent(normalized, encode_png(image))
            with self._connect(write=True) as db:
                db.execute(
                    "INSERT OR IGNORE INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (identity, title, name, description.format, description.source_mode,
                     description.width, description.height, len(raw), _encode(metadata or {}), clock()),
                )
        return self.asset(identity)

    def seed_samples(self, directory):
        samples = Path(directory)
        try:
            index = json.loads((samples / "index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            raise RuntimeError("The bundled contact-scan library cannot be opened.") from err
        for row in index:
            path = samples / base_filename(row["file"])
            raw = path.read_bytes()
            key = image_digest(raw)
            existing = self._lookup_asset(key)
            if existing is not None:
                source, normalized = self._paths(key)
                if source.is_file() and normalized.is_file():
                    continue
            self.add_asset(raw, path.name, row["title"], {
                "sample": row["key"],
                "issue": row["issue"],
                "tag": row["tag"],
                "simulated": True,
            })

    def assets(self):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM assets ORDER BY added DESC, title, id").fetchall()
        return [Asset.from_row(row) for row in rows]

    def _lookup_asset(self, identity):
        with self._connect() as db:
            row = db.execute("SELECT * FROM assets WHERE id=?", (identity,)).fetchone()
        return Asset.from_row(row) if row else None

    def asset(self, identity):
        asset = self._lookup_asset(_valid_asset_key(identity))
        if asset is None:
            raise MissingAsset()
        return asset

    def rename_asset(self, identity, title):
        asset = self.asset(identity)
        name = validate_text(title, "Original title", 240)
        if not name:
            raise FrameCueError("Enter an original title.")
        with self._connect(write=True) as db:
            db.execute("UPDATE assets SET title=? WHERE id=?", (name, asset.key))
        return self.asset(identity)

    def source_path(self, asset, normalized=False):
        paths = self._paths(asset.key)
        target = paths[int(normalized)]
        if not target.is_file():
            raise MissingAsset("The stored original pixels are missing.")
        return target

    def defaults(self, identity):
        with self._connect() as db:
            row = db.execute("SELECT settings FROM defaults WHERE asset_id=?", (identity,)).fetchone()
        return json.loads(row[0]) if row else None

    def update_defaults(self, identity, settings):
        self.asset(identity)
        content = _encode(settings)
        if len(content.encode("utf-8")) > 24_000:
            raise FrameCueError("The retained setup is too large to save.", 413)
        with self._connect(write=True) as db:
            db.execute(
                "INSERT INTO defaults VALUES (?, ?, ?) ON CONFLICT(asset_id) DO UPDATE SET "
                "settings=excluded.settings, modified=excluded.modified", (identity, content, clock()),
            )
        return settings

    @staticmethod
    def _observation_sql(condition):
        return (
            "SELECT observations.*, (adoptions.observation_id IS NOT NULL) AS adopted "
            "FROM observations LEFT JOIN adoptions ON observations.id=adoptions.observation_id "
            f"WHERE {condition}"
        )

    def observation(self, identity):
        target = _valid_observation_key(identity)
        with self._connect() as db:
            row = db.execute(self._observation_sql("observations.id=?"), (target,)).fetchone()
        if not row:
            raise FrameCueError("This saved reading is absent.", 404)
        return Observation.from_row(row)

    def observations(self, asset_id, tool=None):
        self.asset(asset_id)
        condition = "observations.asset_id=?"
        args = (asset_id,)
        if tool:
            condition += " AND observations.tool=?"
            args += (tool,)
        query = self._observation_sql(condition) + " ORDER BY observations.updated DESC, observations.created DESC, observations.id"
        with self._connect() as db:
            rows = db.execute(query, args).fetchall()
        return [Observation.from_row(row) for row in rows]

    def add_observation(self, asset_id, tool, title, note, document):
        self.asset(asset_id)
        key = secrets.token_hex(12)
        title = validate_text(title, "Reading title", 240, "Untitled reading")
        note = validate_text(note, "Reading note", MAX_NOTE_BYTES)
        result_json = _encode(document)
        if len(result_json.encode("utf-8")) > MAX_RECORD_BYTES:
            raise FrameCueError("The saved result exceeds the evidence budget. Use a smaller box.", 413)
        now = clock()
        fields = (key, asset_id, tool, title, note, result_json, now, now)
        with self._connect(write=True) as db:
            db.execute(
                "INSERT INTO observations(id, asset_id, tool, title, note, document, created, updated) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?)", fields,
            )
        return self.observation(key)

    def update_observation(self, identity, title, note, version):
        item = self.observation(identity)
        title = validate_text(title, "Reading title", 240, item.title)
        note = validate_text(note, "Reading note", MAX_NOTE_BYTES, item.note)
        with self._connect(write=True) as db:
            changed = db.execute(
                "UPDATE observations SET title=?, note=?, updated=?, version=version+1 WHERE id=? AND version=?",
                (title, note, clock(), item.key, version),
            )
            if not changed.rowcount:
                raise FrameCueError("The saved reading changed in another window. Reopen it before saving.", 409)
        return self.observation(item.key)

    def adopt(self, identity):
        with self._connect(write=True) as db:
            selected = db.execute(
                "SELECT asset_id, tool FROM observations WHERE id=?", (_valid_observation_key(identity),)
            ).fetchone()
            if selected is None:
                raise FrameCueError("This saved reading is absent.", 404)
            db.execute(
                "INSERT INTO adoptions VALUES (?, ?, ?, ?) ON CONFLICT(asset_id, tool) "
                "DO UPDATE SET observation_id=excluded.observation_id, confirmed=excluded.confirmed",
                (selected[0], selected[1], identity, clock()),
            )
        return self.observation(identity)

    def adoption(self, asset_id, tool):
        with self._connect() as db:
            row = db.execute("SELECT observation_id FROM adoptions WHERE asset_id=? AND tool=?", (asset_id, tool)).fetchone()
        return self.observation(row[0]) if row else None

    def clear_adoption(self, asset_id, tool):
        self.asset(asset_id)
        with self._connect(write=True) as db:
            db.execute("DELETE FROM adoptions WHERE asset_id=? AND tool=?", (asset_id, tool))
