"""Locate Japanese audition sources delivered to the receiver's workspace."""
from collections import deque
from os.path import normpath
from pathlib import Path
import struct
import wave

from pipeline.src.shared.common import DATA, ROOT, WORK


GENSHIN_WORK = WORK/'japanese/Genshin'
GENSHIN_DATA = DATA/'japanese/AI-Hobbyist/Genshin/日语 - Japanese'
DUPLEX_WORK = WORK/'japanese/DuplexChat'
DUPLEX_DATA = DATA/'japanese/DuplexChat/audio'
DUPLEX_MOUNT = ROOT.parent/'data/duplexchat-jp/audio'


class OriginalAudioMissing(FileNotFoundError):
    """The migrated stage record refers to an original unavailable on this machine."""
    label = '原始音频待接入'


def workspace_path(source, *roots):
    """Follow workspace-local links, checking each target before accessing it."""
    workspace = ROOT.parent
    if '..' in source.parts or not any(source.is_relative_to(root) for root in roots):
        raise OriginalAudioMissing(str(source))
    remaining = deque(source.relative_to(workspace).parts)
    path = workspace
    links = 0
    while remaining:
        path = path/remaining.popleft()
        if path.is_symlink():
            target = Path(normpath(path.parent/path.readlink()))
            links += 1
            if links > 40 or not target.is_relative_to(workspace):
                raise OriginalAudioMissing(str(source))
            remaining.extendleft(reversed(target.relative_to(workspace).parts))
            path = workspace
    if any(path.is_relative_to(root) for root in roots):
        return path
    raise OriginalAudioMissing(str(source))


def workspace_file(source, *roots):
    path = workspace_path(source, *roots)
    if not path.is_file():
        raise OriginalAudioMissing(str(source))
    return path


def mounted_original(source, base):
    if base == GENSHIN_WORK:
        return workspace_file(source, GENSHIN_DATA)
    if base == DUPLEX_WORK:
        try:
            return workspace_file(source, DUPLEX_DATA, DUPLEX_MOUNT)
        except OriginalAudioMissing:
            if not source.is_relative_to(DUPLEX_DATA):
                raise
        return workspace_file(DUPLEX_MOUNT/source.relative_to(DUPLEX_DATA), DUPLEX_MOUNT)
    return source


def copy_pcm16_preview(source, output, start, duration):
    """Copy native PCM frames from an ordinary WAV. Other formats use the decoder."""
    with source.open('rb') as stream:
        header = stream.read(36)
        if len(header) < 36 or header[8:16] != b'WAVEfmt ' or header[:4] != b'RIFF':
            return False
        format_tag, channels, rate, _, block_size, bits = struct.unpack_from('<HHIIHH', header, 20)
        if format_tag != 1 or bits != 16 or channels not in (1, 2) or block_size != 2 * channels or not rate:
            return False
        stream.seek(0)
        try:
            with wave.open(stream, 'rb') as reader:
                first = max(0, int(start * rate + 0.5))
                last = min(reader.getnframes(), int((start + duration) * rate + 0.5))
                if last <= first:
                    raise ValueError('切片没有音频采样')
                reader.setpos(first)
                pcm = reader.readframes(last - first)
        except (EOFError, wave.Error, struct.error):
            return False
    if len(pcm) != (last - first) * block_size:
        return False
    with wave.open(str(output), 'wb') as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(pcm)
    return True
