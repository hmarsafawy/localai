"""Whether a file is on a network drive, where SQLite's locking can't be
trusted. Why, with what was measured, is in docs/database.md ("Network drives").

- Windows: the type Windows gives the file's drive. Mapped drive letters,
  shares (`\\\\server\\share`) and WSL's files (`\\\\wsl$\\...`) are all remote.
- Linux: the type of the filesystem the file is on, from the kernel's list of
  mounts.
- Elsewhere, such as macOS, it isn't checked.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path, PurePosixPath

# GetDriveTypeW's answer for a network drive.
DRIVE_REMOTE = 4

# Linux's filesystem types for files that live on another machine, or on the
# other side of a VM, and what to call each in a message.
NETWORK_FILESYSTEMS = {
    "nfs": "an NFS share",
    "nfs4": "an NFS share",
    # The kernel's SMB client registers both names.
    "cifs": "a Windows (SMB) share",
    "smb3": "a Windows (SMB) share",
    # How WSL 2 shows the Windows drives (/mnt/c), and how VMs share a host's folders.
    "9p": "a 9p share (WSL shows the Windows drives this way, so there a local disk means Linux's own files)",
}

MOUNTS = Path("/proc/self/mounts")


def network_drive(path: Path) -> str | None:
    """What kind of network drive `path` is on, worded to follow "on", or None
    for a local disk. A path that's a link is judged by where it leads. When it
    can't be told, it's taken to be local."""
    resolved = path.resolve()
    if sys.platform == "win32":
        drive = os.path.splitdrive(resolved)[0]
        return "a network drive" if drive and _drive_type(drive + "\\") == DRIVE_REMOTE else None
    if sys.platform == "linux":
        try:
            mounts = MOUNTS.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return NETWORK_FILESYSTEMS.get(filesystem_type(PurePosixPath(resolved), mounts) or "")
    return None


def _drive_type(root: str) -> int:
    """GetDriveTypeW for a drive's root, such as `C:\\` or `\\\\server\\share\\`."""
    if sys.platform != "win32":
        raise OSError("drive types are only read on Windows")
    import ctypes

    return int(ctypes.windll.kernel32.GetDriveTypeW(root))


def filesystem_type(path: PurePosixPath, mounts: str) -> str | None:
    """The type of the filesystem that holds `path`, from the text of
    /proc/self/mounts: the mount with the deepest mount point that contains it.
    A path that isn't there yet is on the mount of the folder it would be made in."""
    found: tuple[int, str] | None = None
    for line in mounts.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        mount_point = PurePosixPath(_unescape(fields[1]))
        if mount_point == path or mount_point in path.parents:
            depth = len(mount_point.parts)
            # `>=`: a later mount on the same folder hides the earlier one.
            if found is None or depth >= found[0]:
                found = (depth, fields[2])
    return found[1] if found else None


def _unescape(field: str) -> str:
    # The kernel writes a space, tab, newline or backslash in a mount point as
    # \040, \011, \012 or \134, since the fields are separated by spaces.
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), field)
