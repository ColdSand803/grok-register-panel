"""Process discovery and termination scoped to one project root."""

from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path

import psutil

try:
    from secure_files import atomic_write_text
except ImportError:  # running from webui/
    import sys

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from secure_files import atomic_write_text


class ProcessInspectionError(RuntimeError):
    pass


PROCESS_ERRORS = (psutil.Error, OSError, TypeError, ValueError)

# One full process-table scan costs tens of ms per process on Windows, where
# cwd/cmdline each read the target PEB. The panel polls several endpoints that
# all need the same answer, so scans are shared for a short window instead of
# repeated per caller.
SNAPSHOT_TTL_SECONDS = 1.5
_SNAPSHOT_CACHE: tuple[float, object, tuple[dict, ...]] | None = None
_SNAPSHOT_GUARD = threading.Lock()


def invalidate_process_snapshots() -> None:
    """Drop the cached scan so the next read re-enumerates."""
    global _SNAPSHOT_CACHE
    with _SNAPSHOT_GUARD:
        _SNAPSHOT_CACHE = None


def _is_candidate_info(info: object) -> bool:
    """True when a process could be a managed interpreter.

    Only the cheap `name` attribute is consulted. A process that does not
    report a name is kept as a candidate rather than dropped, so the deeper
    cwd/cmdline check stays authoritative and callers supplying partial
    process objects are not silently filtered out.
    """
    if not isinstance(info, dict):
        return True
    if "name" not in info:
        return True
    name = info.get("name")
    if not name:
        return True
    return "python" in str(name).lower()


def _scan_process_snapshots() -> tuple[dict, ...]:
    """Enumerate managed-process candidates.

    Reading cwd/cmdline opens each process and reads its PEB, which dominates
    the scan (measured ~10s for both attributes across ~430 Windows
    processes). Managed processes are always interpreters running a project
    script, so a cheap name pass narrows the set first and the expensive
    attributes are fetched only for those few candidates.
    """
    snapshots = []
    try:
        candidates = [
            process
            for process in psutil.process_iter(attrs=("pid", "name"), ad_value=None)
            if _is_candidate_info(getattr(process, "info", None))
        ]
    except (psutil.Error, OSError) as exc:
        raise ProcessInspectionError(
            "无法读取系统进程列表；Linux 容器请确认 /proc 已挂载，"
            "macOS/Windows 请重新安装 requirements.txt 中的 psutil"
        ) from exc
    for process in candidates:
        snapshot = _process_snapshot(process)
        if snapshot is not None:
            snapshots.append(snapshot)
    return tuple(snapshots)


def process_snapshots(*, max_age: float | None = None) -> tuple[dict, ...]:
    """Return process snapshots, reusing a recent scan when one is available.

    Concurrent callers share a single scan: the lock is held across the
    enumeration so that request threads arriving together wait for one result
    rather than each starting its own scan.
    """
    global _SNAPSHOT_CACHE
    ttl = SNAPSHOT_TTL_SECONDS if max_age is None else max_age
    # Keyed on the enumerator itself so that replacing psutil.process_iter
    # (tests, fakes) never serves results captured from the previous source.
    source = psutil.process_iter
    with _SNAPSHOT_GUARD:
        cached = _SNAPSHOT_CACHE
        if cached is not None and ttl > 0:
            captured_at, cached_source, snapshots = cached
            if cached_source is source and (time.monotonic() - captured_at) < ttl:
                return snapshots
        snapshots = _scan_process_snapshots()
        _SNAPSHOT_CACHE = (time.monotonic(), source, snapshots)
        return snapshots


def _process_snapshot(process) -> dict | None:
    try:
        info = getattr(process, "info", None)
        if not isinstance(info, dict) or "cwd" not in info or "cmdline" not in info:
            info = process.as_dict(
                attrs=("pid", "cwd", "cmdline", "create_time"),
                ad_value=None,
            )
        pid = int(info.get("pid"))
        cwd_value = info.get("cwd")
        cmdline_value = info.get("cmdline")
        if not cwd_value or not isinstance(cmdline_value, (list, tuple)):
            return None
        cwd = Path(str(cwd_value)).resolve()
        cmdline = [str(part) for part in cmdline_value if str(part)]
        created = info.get("create_time")
        create_time = float(created) if created is not None else None
        return {
            "pid": pid,
            "cwd": cwd,
            "cmdline": cmdline,
            "create_time": create_time,
        }
    except PROCESS_ERRORS:
        return None


def _resolved_arg(arg: str, cwd: Path) -> Path | None:
    if not arg or arg.startswith("-"):
        return None
    candidate = Path(arg)
    if not candidate.is_absolute():
        candidate = cwd / candidate
    try:
        return candidate.resolve()
    except OSError:
        return None


def _snapshot_matches(
    snapshot: dict,
    root: str | os.PathLike[str],
    script_names: tuple[str, ...] | list[str],
) -> bool:
    project_root = Path(root).resolve()
    process_cwd = snapshot.get("cwd")
    if process_cwd != project_root:
        return False
    expected = {(project_root / name).resolve() for name in script_names}
    return any(
        _resolved_arg(arg, process_cwd) in expected
        for arg in snapshot.get("cmdline") or []
    )


def process_matches(
    pid: int,
    root: str | os.PathLike[str],
    script_names: tuple[str, ...] | list[str],
) -> bool:
    try:
        snapshot = _process_snapshot(psutil.Process(int(pid)))
    except PROCESS_ERRORS:
        return False
    return bool(snapshot and _snapshot_matches(snapshot, root, script_names))


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def find_managed_processes(
    root: str | os.PathLike[str],
    script_names: tuple[str, ...] | list[str],
    *,
    max_age: float | None = None,
) -> list[dict]:
    found = []
    now = time.time()
    for snapshot in process_snapshots(max_age=max_age):
        if not _snapshot_matches(snapshot, root, script_names):
            continue
        pid = snapshot["pid"]
        try:
            pgid = os.getpgid(pid) if os.name == "posix" else None
        except OSError:
            pgid = None
        created = snapshot.get("create_time")
        etime = _format_elapsed(now - created) if created is not None else ""
        found.append(
            {
                "pid": pid,
                "pgid": pgid,
                "etime": etime,
                "cmd": " ".join(snapshot["cmdline"])[:240],
            }
        )
    return sorted(found, key=lambda item: item["pid"])


def write_pid_file(
    path: str | os.PathLike[str],
    pid: int,
) -> None:
    atomic_write_text(path, f"{int(pid)}\n")


def read_verified_pid_file(
    path: str | os.PathLike[str],
    root: str | os.PathLike[str],
    script_names: tuple[str, ...] | list[str],
) -> int | None:
    try:
        pid = int(Path(path).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if process_matches(pid, root, script_names) else None


def terminate_managed_processes(
    root: str | os.PathLike[str],
    script_names: tuple[str, ...] | list[str],
    *,
    grace_seconds: float = 2.0,
) -> list[int]:
    processes = find_managed_processes(root, script_names, max_age=0)
    pids = {item["pid"] for item in processes}
    if not pids:
        return []

    if os.name != "posix":
        _terminate_process_trees(pids, grace_seconds)
        return sorted(pids)

    groups: set[int] = set()
    direct: set[int] = set()
    for pid in pids:
        try:
            pgid = os.getpgid(pid)
        except OSError:
            direct.add(pid)
            continue
        if pgid == pid:
            groups.add(pgid)
        else:
            direct.add(pid)

    for pgid in groups:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            pass
    for pid in direct:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline:
        if not find_managed_processes(root, script_names, max_age=0):
            break
        time.sleep(0.1)

    remaining = find_managed_processes(root, script_names, max_age=0)
    for item in remaining:
        pid = item["pid"]
        try:
            pgid = os.getpgid(pid)
            if pgid == pid:
                os.killpg(pgid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return sorted(pids)


def _terminate_process_trees(pids: set[int], grace_seconds: float) -> None:
    ordered = []
    seen = set()
    for pid in sorted(pids):
        try:
            process = psutil.Process(pid)
            children = process.children(recursive=True)
        except PROCESS_ERRORS:
            continue
        for target in [*reversed(children), process]:
            if target.pid in seen:
                continue
            seen.add(target.pid)
            ordered.append(target)
    for process in ordered:
        try:
            process.terminate()
        except PROCESS_ERRORS:
            pass
    _gone, alive = psutil.wait_procs(ordered, timeout=max(0.0, grace_seconds))
    for process in alive:
        try:
            process.kill()
        except PROCESS_ERRORS:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=2)
