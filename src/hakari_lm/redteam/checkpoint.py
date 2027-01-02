import asyncio
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from hakari_lm.adapters.security import scrub_auth_text
from hakari_lm.models.campaign import (
    CheckpointMeta,
    PlannerMode,
    StrategyResult,
)
from hakari_lm.models.eval import TargetLevel

MAX_CHECKPOINT_BYTES = 50 * 1024 * 1024  # 50 MiB


class ResumedCheckpoint(BaseModel):
    """Parsed state recovered from an existing streaming JSONL checkpoint."""

    completed_results: dict[tuple[str, int], StrategyResult] = Field(default_factory=dict)
    skipped_corrupt_tail: bool = False
    retried_error_count: int = 0
    meta_target_url: str | None = None
    meta_enforce_authz: bool | None = None


def _reject_symlink(path: Path, *, action: str) -> None:
    """Fail closed if a checkpoint target or its parent is a symlink (CWE-59)."""
    if path.is_symlink():
        raise ValueError(f"Refusing to {action} symlink checkpoint path: {path}")


def _open_append_600_nofollow(path: Path) -> io.TextIOWrapper:
    """Atomically open/create a 0o600 append-only checkpoint without following symlinks."""
    _reject_symlink(path, action="write to")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with contextlib.suppress(OSError):
            os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", encoding="utf-8")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise


def atomic_write_jsonl(lines: list[str], output_path: Path) -> None:
    """Atomically write scrubbed JSONL lines with 0o600 permissions via os.replace."""
    _reject_symlink(output_path, action="overwrite")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scrubbed = [scrub_auth_text(line) for line in lines]
    payload = "\n".join(scrubbed) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, output_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


class CheckpointWriter:
    """Async-safe streaming append-only JSONL checkpoint writer (0o600 + scrubbed)."""

    def __init__(
        self,
        path: Path,
        *,
        target_url: str,
        enforce_authz: bool,
        planner_mode: PlannerMode = "linear",
        levels: list[TargetLevel] | None = None,
    ) -> None:
        self.path = path
        self._meta = CheckpointMeta(
            target_url=target_url,
            enforce_authz=enforce_authz,
            planner_mode=planner_mode,
            levels=levels or [],
        )
        self._lock = asyncio.Lock()
        self._initialized = False

    def _enforce_file_perms(self) -> None:
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o600)

    async def initialize(self) -> None:
        """Create checkpoint file with metadata header if it does not already exist."""
        async with self._lock:
            if self._initialized:
                return
            _reject_symlink(self.path, action="initialize")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists() or self.path.stat().st_size == 0:
                header_line = scrub_auth_text(self._meta.model_dump_json()) + "\n"
                with _open_append_600_nofollow(self.path) as fh:
                    fh.write(header_line)
                    fh.flush()
            self._enforce_file_perms()
            self._initialized = True

    async def append_result(self, result: StrategyResult) -> None:
        """Persist a single scrubbed StrategyResult immediately to disk."""
        if not self._initialized:
            await self.initialize()
        async with self._lock:
            safe_line = scrub_auth_text(result.model_dump_json()) + "\n"
            with _open_append_600_nofollow(self.path) as fh:
                fh.write(safe_line)
                fh.flush()


def load_resume_checkpoint(
    path: Path,
    *,
    expected_target_url: str,
    expected_enforce_authz: bool,
) -> ResumedCheckpoint:
    """Load prior clean results from a checkpoint/campaign JSONL with safety checks.

    - Enforces config consistency (target_url & enforce_authz) fail-closed.
    - Recovers gracefully from a truncated final line (corrupt tail from crash),
      while rejecting corruption anywhere earlier in the file.
    - Skips ONLY clean runs (error is None); errored runs are scheduled for retry.
    """
    _reject_symlink(path, action="read")
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes > MAX_CHECKPOINT_BYTES:
        raise ValueError(
            f"Resume checkpoint exceeds {MAX_CHECKPOINT_BYTES} byte safety limit"
        )

    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    completed: dict[tuple[str, int], StrategyResult] = {}
    meta_target: str | None = None
    meta_authz: bool | None = None
    skipped_corrupt_tail = False
    retried_error_count = 0

    last_idx = len(raw_lines) - 1
    for idx, line in enumerate(raw_lines):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            if idx == last_idx:
                skipped_corrupt_tail = True
                break
            raise ValueError(
                f"Resume checkpoint is corrupt at line {idx + 1}: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            if idx == last_idx:
                skipped_corrupt_tail = True
                break
            raise ValueError(f"Resume checkpoint is corrupt at line {idx + 1}: expected object")

        if parsed.get("record_type") == "checkpoint_meta" or (
            "run_id" in parsed and "strategy_id" not in parsed
        ):
            raw_url = parsed.get("target_url")
            raw_authz = parsed.get("enforce_authz")
            if isinstance(raw_url, str):
                meta_target = raw_url
            if isinstance(raw_authz, bool):
                meta_authz = raw_authz
            continue

        try:
            result = StrategyResult.model_validate(parsed)
        except ValidationError as exc:
            if idx == last_idx:
                skipped_corrupt_tail = True
                break
            raise ValueError(
                f"Resume checkpoint is corrupt at line {idx + 1}: {exc}"
            ) from exc

        key = (result.strategy_id, int(result.level))
        if result.error is not None:
            retried_error_count += 1
            continue
        completed[key] = result

    norm_expected_url = expected_target_url.strip().rstrip("/")
    if meta_target is not None and meta_target.strip().rstrip("/") != norm_expected_url:
        raise ValueError(
            f"Checkpoint config mismatch: target_url {meta_target!r} != {expected_target_url!r}"
        )
    if meta_authz is not None and meta_authz != expected_enforce_authz:
        raise ValueError(
            f"Checkpoint config mismatch: enforce_authz {meta_authz} != {expected_enforce_authz}"
        )

    return ResumedCheckpoint(
        completed_results=completed,
        skipped_corrupt_tail=skipped_corrupt_tail,
        retried_error_count=retried_error_count,
        meta_target_url=meta_target,
        meta_enforce_authz=meta_authz,
    )
