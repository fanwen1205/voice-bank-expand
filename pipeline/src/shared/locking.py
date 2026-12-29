"""Use the existing directory locks on Unix and byte-range locks on Windows."""

from contextlib import contextmanager
import os
from pathlib import Path
import time


def lock_file(stream, *, wait=False):
    """Lock until stream is closed. Open the file in a writable mode on Windows."""
    if os.name != "nt":
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        return
    import errno
    import msvcrt

    stream.seek(0)
    while True:
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if not wait:
                raise BlockingIOError("Another process holds this workspace lock") from exc
            time.sleep(0.1)


@contextmanager
def directory_lock(path, *, shared=False, wait=True):
    if os.name == "nt":
        # Windows does not support flock on a directory. Serialize readers too.
        with (Path(path) / ".voice-bank.lock").open("a+b") as f:
            lock_file(f, wait=wait)
            yield
        return
    import fcntl

    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(fd, mode | (0 if wait else fcntl.LOCK_NB))
        yield
    finally:
        os.close(fd)
