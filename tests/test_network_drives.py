from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

import pytest

from services import network_drives
from services.network_drives import DRIVE_REMOTE, filesystem_type, network_drive

# As /proc/self/mounts writes them. The first two are WSL 2's own, copied from
# Ubuntu 24.04 on Windows 10: its Windows drives are 9p.
MOUNTS = r"""/dev/sdd / ext4 rw,relatime,discard,errors=remount-ro,data=ordered 0 0
C:\134 /mnt/c 9p rw,noatime,aname=drvfs;path=C:\;uid=1000;gid=1000;symlinkroot=/mnt/,cache=0x5,access=client 0 0
tmpfs /mnt/cache tmpfs rw 0 0
nas:/export /srv nfs4 rw,vers=4.2 0 0
/dev/sdb1 /srv/local ext4 rw 0 0
//nas/my\040files /mnt/my\040files cifs rw,vers=3.1.1 0 0
/dev/sdc1 /mnt/over ext4 rw 0 0
nas:/over /mnt/over nfs rw 0 0
"""


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/home/sam/localai/localai.db", "ext4"),
        ("/mnt/c/Users/sam/localai/localai.db", "9p"),
        ("/mnt/c", "9p"),
        # Not inside /mnt/c, though its name starts the same.
        ("/mnt/cache/localai.db", "tmpfs"),
        ("/srv/localai/localai.db", "nfs4"),
        # A local disk mounted inside a share.
        ("/srv/local/localai.db", "ext4"),
        # A space in a mount point is written \040.
        ("/mnt/my files/localai.db", "cifs"),
        # A later mount on the same folder hides the earlier one.
        ("/mnt/over/localai.db", "nfs"),
    ],
)
def test_a_path_is_on_the_deepest_mount_that_holds_it(path: str, expected: str) -> None:
    assert filesystem_type(PurePosixPath(path), MOUNTS) == expected


def test_no_mounts_tells_nothing() -> None:
    assert filesystem_type(PurePosixPath("/srv/localai.db"), "") is None


def test_a_temporary_folder_is_on_a_local_disk(tmp_path: Path) -> None:
    assert network_drive(tmp_path / "localai.db") is None


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="reads Linux's mounts")


@linux_only
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/mnt/c/Users/sam/localai/localai.db", "a 9p share (WSL shows the Windows drives this way"),
        ("/srv/localai/localai.db", "an NFS share"),
        ("/mnt/my files/localai.db", "a Windows (SMB) share"),
        ("/home/sam/localai/localai.db", None),
    ],
)
def test_linux_names_the_network_filesystem(
    path: str, expected: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mounts = tmp_path / "mounts"
    mounts.write_text(MOUNTS, encoding="utf-8")
    monkeypatch.setattr(network_drives, "MOUNTS", mounts)
    found = network_drive(Path(path))
    assert found == expected if expected is None else (found or "").startswith(expected)


@linux_only
def test_a_link_is_judged_by_where_it_leads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    share = (tmp_path / "share").resolve()
    share.mkdir()
    (tmp_path / "link").symlink_to(share, target_is_directory=True)
    mounts = tmp_path / "mounts"
    mounts.write_text(f"/dev/sda1 / ext4 rw 0 0\nnas:/export {share} nfs rw 0 0\n", encoding="utf-8")
    monkeypatch.setattr(network_drives, "MOUNTS", mounts)
    assert network_drive(tmp_path / "link" / "localai.db") == "an NFS share"


@linux_only
def test_linux_takes_a_path_as_local_when_its_mounts_cant_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(network_drives, "MOUNTS", tmp_path / "not-there")
    assert network_drive(Path("/srv/localai/localai.db")) is None


windows_only = pytest.mark.skipif(sys.platform != "win32", reason="reads Windows' drive types")


@windows_only
@pytest.mark.parametrize(("drive_type", "expected"), [(DRIVE_REMOTE, "a network drive"), (3, None)])
def test_windows_asks_about_the_drives_root(
    drive_type: int, expected: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots: list[str] = []

    def answer(root: str) -> int:
        roots.append(root)
        return drive_type

    monkeypatch.setattr(network_drives, "_drive_type", answer)
    assert network_drive(Path(r"Z:\localai\localai.db")) == expected
    assert roots == ["Z:\\"]


@windows_only
def test_windows_sees_a_share_as_a_network_drive(tmp_path: Path) -> None:
    """Through the admin share of this machine's own C: drive, which is SMB
    all the same. Where there's no such share, there's nothing to test with."""
    drive, rest = tmp_path.drive, str(tmp_path)[len(tmp_path.drive) :]
    share = rf"\\localhost\{drive[0]}$"
    if network_drives._drive_type(share + "\\") != DRIVE_REMOTE:
        pytest.skip(f"{share} isn't shared here")
    assert network_drive(Path(share + rest) / "localai.db") == "a network drive"
