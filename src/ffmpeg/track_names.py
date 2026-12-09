"""Escribe el nombre de cada pista de audio en un MP4 como VLC lo lee.

FFmpeg guarda ``-metadata:s:a:N title=...`` en el átomo ``udta/titl`` (formato
3GPP) en las versiones recientes. VLC no lee ese átomo: lee ``udta/name``
(``©nam``). Con ``titl`` el menú Audio > Pista de audio sigue enseñando el
idioma ("Inglés") y el nombre que el usuario escribió no aparece, aunque
ffprobe sí lo muestre como ``title``.

Este módulo añade ``udta/name`` a cada pista de audio de un MP4 ya terminado,
sin recodificar y sin depender de la versión de FFmpeg. Es un parche de
contenedor: lee ``moov``, reconstruye cada ``trak`` de audio con el nombre
pedido y escribe el archivo de nuevo. Si ``moov`` va antes que ``mdat``, ajusta
los ``stco``/``co64`` por el cambio de tamaño para no romper las posiciones.
"""

from __future__ import annotations

import logging
import os
import struct

logger = logging.getLogger(__name__)

_AUDIO_HANDLER = b"soun"
_NAME_ATOMS = {b"name", b"\xa9nam", b"titl"}


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _iter(buf: bytes, start: int, end: int):
    """Recorre las cajas de ``buf`` entre ``start`` y ``end``."""
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack_from(">I4s", buf, pos)
        header = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield kind, pos, size, header
        pos += size


def _iter_file(handle, start: int, end: int):
    """Recorre las cajas de un archivo sin cargarlo entero en memoria."""
    pos = start
    while pos + 8 <= end:
        handle.seek(pos)
        head = handle.read(8)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head)
        header = 8
        if size == 1:
            extra = handle.read(8)
            if len(extra) < 8:
                return
            size = struct.unpack(">Q", extra)[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield kind, pos, size, header
        pos += size


def _is_audio_trak(trak: bytes) -> bool:
    start = 16 if struct.unpack_from(">I", trak, 0)[0] == 1 else 8
    for kind, pos, size, header in _iter(trak, start, len(trak)):
        if kind != b"mdia":
            continue
        for inner_kind, inner_pos, inner_size, inner_header in _iter(
            trak, pos + header, pos + size
        ):
            if inner_kind != b"hdlr":
                continue
            payload = trak[inner_pos + inner_header:inner_pos + inner_size]
            if len(payload) >= 12:
                return payload[8:12] == _AUDIO_HANDLER
            return False
    return False


def _set_name_in_udta(payload: bytes, title: bytes) -> bytes:
    """Quita los ``name`` viejos y añade el nuevo al final de ``udta``."""
    parts = []
    for kind, pos, size, header in _iter(payload, 0, len(payload)):
        if kind in _NAME_ATOMS and kind != b"titl":
            continue
        parts.append(payload[pos:pos + size])
    parts.append(_box(b"name", title))
    return b"".join(parts)


def _patch_trak(trak: bytes, title: bytes) -> bytes:
    header = 8
    if struct.unpack_from(">I", trak, 0)[0] == 1:
        header = 16
    parts = []
    found = False
    for kind, pos, size, _hdr in _iter(trak, header, len(trak)):
        raw = trak[pos:pos + size]
        if kind == b"udta":
            found = True
            inner = raw[_hdr:]
            raw = _box(b"udta", _set_name_in_udta(inner, title))
        parts.append(raw)
    if not found:
        parts.append(_box(b"udta", _box(b"name", title)))
    return _box(b"trak", b"".join(parts))


def _patch_moov(moov: bytes, titles: list[str]) -> bytes:
    header = 16 if struct.unpack_from(">I", moov, 0)[0] == 1 else 8
    parts = []
    audio_position = 0
    for kind, pos, size, _hdr in _iter(moov, header, len(moov)):
        raw = moov[pos:pos + size]
        if kind == b"trak" and _is_audio_trak(raw):
            title = titles[audio_position] if audio_position < len(titles) else ""
            audio_position += 1
            if title:
                raw = _patch_trak(raw, title.encode("utf-8"))
        parts.append(raw)
    return _box(b"moov", b"".join(parts))


_OFFSET_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def _shift_offsets(buf: bytes, delta: int, threshold: int) -> bytes:
    """Suma ``delta`` a los offsets de ``stco``/``co64`` que apuntan tras ``moov``."""
    data = bytearray(buf)
    for kind, pos, size, header in _iter(buf, 0, len(buf)):
        if kind in _OFFSET_CONTAINERS:
            data[pos + header:pos + size] = _shift_offsets(
                buf[pos + header:pos + size], delta, threshold
            )
            continue
        if kind not in (b"stco", b"co64"):
            continue
        width = 4 if kind == b"stco" else 8
        prefix = header + 4  # version/flags
        count_at = prefix
        if count_at + 4 > pos + size:
            continue
        count = struct.unpack_from(">I", buf, pos + count_at)[0]
        entry = pos + count_at + 4
        fmt = ">I" if width == 4 else ">Q"
        for index in range(count):
            at = entry + index * width
            if at + width > pos + size:
                break
            value = struct.unpack_from(fmt, buf, at)[0]
            if value > threshold:
                struct.pack_into(fmt, data, at, value + delta)
    return bytes(data)


def write_audio_track_names(path: str, titles: list[str]) -> bool:
    """Escribe ``titles`` en las pistas de audio del MP4 ``path``.

    ``titles`` va en orden de pista de audio; las cadenas vacías dejan esa
    pista como está. Devuelve True si el archivo cambió.
    """
    if not titles or not any(titles):
        return False
    if not os.path.isfile(path) or os.path.getsize(path) < 32:
        return False
    try:
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            boxes = list(_iter_file(handle, 0, size))
            moov = next((b for b in boxes if b[0] == b"moov"), None)
            if moov is None:
                return False
            if any(b[0] == b"moof" for b in boxes):
                return False
            _, moov_start, moov_size, _ = moov
            handle.seek(moov_start)
            moov_raw = handle.read(moov_size)
        if len(moov_raw) != moov_size:
            return False
        new_moov = _patch_moov(moov_raw, titles)
        if new_moov == moov_raw:
            return False
        delta = len(new_moov) - moov_size
        if delta:
            media_after = any(
                kind in (b"mdat", b"moof")
                and start > moov_start
                for kind, start, _s, _h in boxes
            )
            if media_after:
                new_moov = _shift_offsets(new_moov, delta, moov_start)
        tmp_path = path + ".names.tmp"
        try:
            with open(path, "rb") as handle, open(tmp_path, "wb") as out:
                remaining = moov_start
                while remaining > 0:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    remaining -= len(chunk)
                out.write(new_moov)
                handle.seek(moov_start + moov_size)
                while True:
                    chunk = handle.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        return True
    except Exception:
        logger.exception("Could not write MP4 audio track names in %s", path)
        return False


def output_audio_titles(ffmpeg_path: str, input_path: str, settings) -> list[str]:
    """Nombres que deben salir, en orden de pista de audio del archivo final."""
    from src.ffmpeg.runner import (
        KEEP_ALL_AUDIO,
        get_audio_streams,
        parse_audio_stream_index,
    )

    settings = settings or {}
    if settings.get("audio") == "noaudio":
        return []
    titles = settings.get("audio_track_titles")
    if not isinstance(titles, (list, tuple)):
        return []
    normalized = [str(title or "").strip() for title in titles]
    if not any(normalized):
        return []
    selected = parse_audio_stream_index(settings.get("audio_stream_index", 0))
    if selected == KEEP_ALL_AUDIO:
        indices = list(range(len(normalized)))
    elif 0 <= selected < len(normalized):
        indices = [selected]
    else:
        return []
    source_titles: list[str] = []
    try:
        source_titles = [
            str(track.get("title") or "")
            for track in get_audio_streams(ffmpeg_path, input_path)
        ]
    except Exception:
        pass
    result = []
    for index in indices:
        title = normalized[index] if index < len(normalized) else ""
        if not title and index < len(source_titles):
            title = source_titles[index]
        result.append(title)
    return result


def apply_to_render(ffmpeg_path: str, input_path: str, output_path: str, settings) -> None:
    """Escribe los nombres de pista del editor en un render MP4 terminado.

    Nunca lanza: el render ya está publicado y un fallo aquí solo deja el
    nombre como estaba (FFmpeg ya escribió ``title``/``handler_name``).
    """
    try:
        fmt = str((settings or {}).get("format") or "").lower()
        if not fmt:
            fmt = os.path.splitext(str(output_path))[1].lstrip(".").lower()
        if fmt not in ("mp4", "mov", "m4v"):
            return
        if (settings or {}).get("join_clips"):
            return
        titles = output_audio_titles(ffmpeg_path, input_path, settings)
        if titles:
            write_audio_track_names(output_path, titles)
    except Exception:
        logger.exception("Could not apply audio track names to %s", output_path)
