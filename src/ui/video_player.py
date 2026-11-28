"""Reproductor de vídeo mudo y panel de comparación para las herramientas.

``QMediaPlayer`` usa el backend FFmpeg que ya viaja en el bundle: reproduce
MKV, HEVC y el resto de formatos de la app sin abrir una ventana de consola
por fotograma, que es lo que hacía la extracción con ``ffmpeg.exe``. El vídeo
va siempre SIN salida de audio: en el editor de sincronía el sonido lo pone
``QAudioSink`` (original o pista añadida), y en las herramientas no hace falta.

``VideoPlayerPanel`` añade transporte (Play/Pause, barra y tiempo) y, si se
pide, una segunda vista con el resultado de una transformación (pixelar,
blur) que se actualiza mientras el vídeo se reproduce.
"""

from __future__ import annotations

import os
import time

from PySide6.QtCore import QObject, QRectF, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# El backend FFmpeg es el único que abre MKV/HEVC sin depender de los codecs
# instalados en Windows. Debe fijarse antes de crear el primer QMediaPlayer;
# app.py también lo fija al arrancar.
os.environ.setdefault("QT_MEDIA_BACKEND", "ffmpeg")

# Los fotogramas se reducen antes de entregarlos a la interfaz: es una
# previsualización, y así el pintado y el filtro de comparación cuestan poco.
PREVIEW_WIDTH = 480
PREVIEW_HEIGHT = 270
FRAME_INTERVAL_SECONDS = 1.0 / 30.0


def format_clock(seconds: float, tenths: bool = True) -> str:
    """``M:SS.d`` compacto para las etiquetas de tiempo."""
    seconds = max(0.0, float(seconds or 0.0))
    whole = int(seconds)
    text = f"{whole // 60}:{whole % 60:02d}"
    if tenths:
        text += f".{int((seconds - whole) * 10)}"
    return text


class VideoPlayer(QObject):
    """``QMediaPlayer`` mudo con fotogramas ya escalados y señales simples."""

    frame_ready = Signal(QImage)
    position_changed = Signal(float)
    duration_changed = Signal(float)
    playing_changed = Signal(bool)
    error = Signal(str)
    ended = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._player = QMediaPlayer(self)
        self._sink = QVideoSink(self)
        self._player.setVideoSink(self._sink)
        # Sin QAudioOutput el vídeo se reproduce mudo: el sonido del editor de
        # sincronía sale de QAudioSink y el de las herramientas no se usa.
        self._player.setAudioOutput(None)
        # En cola: el fotograma se convierte y se pinta siempre en el hilo de
        # la interfaz, aunque el backend lo entregue desde su hilo de decode.
        self._sink.videoFrameChanged.connect(
            self._on_frame, Qt.ConnectionType.QueuedConnection
        )
        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)
        self._player.playbackStateChanged.connect(self._on_state)
        self._player.mediaStatusChanged.connect(self._on_status)
        self._player.errorOccurred.connect(self._on_error)
        self._last_frame = 0.0
        self._pending_start = None
        self._source = ""
        self._play_requested = False
        self._active = False

    # ------------------------------------------------------------------ API
    def load(self, path: str, *, start: float = 0.0) -> None:
        self._active = False
        self._player.stop()
        self._source = str(path or "")
        self._pending_start = max(0.0, float(start))
        self._last_frame = 0.0
        self._play_requested = False
        if not self._source:
            return
        self._player.setSource(QUrl.fromLocalFile(os.path.abspath(self._source)))
        self._active = True
        # En PausedState el primer fotograma se pinta sin arrancar el sonido.
        self._player.pause()

    def play(self, seconds: float | None = None) -> None:
        self._play_requested = True
        if seconds is not None:
            target = max(0.0, float(seconds))
            current = self._player.position() / 1000.0
            if not self.is_playing() or abs(current - target) > 0.25:
                self._set_position(target)
        elif self._player.position() >= max(0, self._player.duration() - 100):
            self._set_position(0.0)
        self._player.play()

    def pause(self) -> None:
        self._play_requested = False
        self._player.pause()

    def seek(self, seconds: float) -> None:
        self._set_position(max(0.0, float(seconds)))

    def stop(self) -> None:
        # Primero se dejan de aceptar fotogramas: los que estuvieran en cola
        # no pueden tocar un QImage cuyo frame ya se liberó.
        self._active = False
        self._player.stop()
        self._player.setSource(QUrl())
        self._pending_start = None
        self._source = ""
        self._last_frame = 0.0
        self._play_requested = False

    def _set_position(self, seconds: float) -> None:
        """Guarda la posición también mientras el medio aún carga.

        ``QMediaPlayer.setPosition`` antes de ``LoadedMedia`` no siempre se
        aplica; al cargar se recupera esta última petición.
        """
        target = max(0.0, float(seconds))
        status = self._player.mediaStatus()
        if status in (
            QMediaPlayer.MediaStatus.NoMedia,
            QMediaPlayer.MediaStatus.LoadingMedia,
        ):
            self._pending_start = target
        self._player.setPosition(int(target * 1000))

    def position(self) -> float:
        return self._player.position() / 1000.0

    def duration(self) -> float:
        return self._player.duration() / 1000.0

    def is_playing(self) -> bool:
        return (
            self._player.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        )

    def has_source(self) -> bool:
        return bool(self._source)

    # -------------------------------------------------------------- interno
    def _on_frame(self, frame) -> None:
        if not self._active or not frame.isValid():
            return
        now = time.monotonic()
        # Mientras suena se limita a ~20 fps para no castigar la interfaz; en
        # pausa el fotograma pedido siempre se pinta, aunque llegue seguido.
        if self.is_playing() and now - self._last_frame < FRAME_INTERVAL_SECONDS:
            return
        image = frame.toImage()
        if image.isNull():
            return
        # copy() fuerza una copia propia: el QImage que devuelve toImage()
        # puede compartir datos con el QVideoFrame, que se libera al volver
        # de la señal. Guardarlo sin detach era lo que hacía crashear el
        # pintado unos fotogramas después.
        image = image.convertToFormat(QImage.Format.Format_RGB32).copy()
        self._last_frame = now
        if image.width() > PREVIEW_WIDTH or image.height() > PREVIEW_HEIGHT:
            image = image.scaled(
                PREVIEW_WIDTH,
                PREVIEW_HEIGHT,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self.frame_ready.emit(image)

    def _on_position(self, milliseconds: int) -> None:
        self.position_changed.emit(max(0.0, milliseconds / 1000.0))

    def _on_duration(self, milliseconds: int) -> None:
        self.duration_changed.emit(max(0.0, milliseconds / 1000.0))

    def _on_state(self, state) -> None:
        self.playing_changed.emit(
            state == QMediaPlayer.PlaybackState.PlayingState
        )

    def _on_status(self, status) -> None:
        if status == QMediaPlayer.MediaStatus.LoadedMedia:
            if self._pending_start is not None:
                self._player.setPosition(int(self._pending_start * 1000))
                self._pending_start = None
            if self._play_requested:
                self._player.play()
            else:
                # Sin play(): solo el fotograma de esa posición.
                self._player.pause()
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.ended.emit()

    def _on_error(self, _error, _message: str) -> None:
        text = self._player.errorString() or "Could not play this video."
        self.error.emit(text)


class VideoPreview(QWidget):
    """Fotograma ajustado al widget, con rótulo y hora opcionales."""

    def __init__(
        self,
        parent=None,
        *,
        caption: str = "",
        show_time: bool = False,
        minimum: tuple[int, int] = (280, 170),
    ):
        super().__init__(parent)
        self.setMinimumSize(*minimum)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._image = QImage()
        self._pixmap = QPixmap()
        self._message = "Loading picture…"
        self._caption = caption
        self._time = 0.0
        self._show_time = show_time

    def set_frame(self, image: QImage) -> None:
        if image.isNull():
            return
        # QPixmap solo se puede crear en el hilo de la interfaz y copia los
        # píxeles a memoria gráfica propia; el QImage del vídeo queda libre.
        if QThread.currentThread() != self.thread():
            return
        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            return
        self._image = image.copy()
        self._pixmap = pixmap
        self._message = ""
        self.update()

    def set_message(self, message: str) -> None:
        self._image = QImage()
        self._pixmap = QPixmap()
        self._message = str(message or "")
        self.update()

    def set_time(self, seconds: float) -> None:
        self._time = max(0.0, float(seconds))
        if self._show_time:
            self.update()

    def set_caption(self, text: str) -> None:
        self._caption = str(text or "")
        self.update()

    def paintEvent(self, _event):  # noqa: N802 (API de Qt)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b1020"))
        painter.setPen(QPen(QColor("#1f2c4c"), 1))
        painter.drawRoundedRect(
            self.rect().adjusted(0, 0, -1, -1), 8, 8
        )
        area = self.rect().adjusted(1, 1, -1, -1)
        if not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                area.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(1.0)
            x = area.left() + (area.width() - scaled.width()) // 2
            y = area.top() + (area.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
            if self._caption:
                self._paint_badge(
                    painter, x + 8, y + 8, self._caption, color="#c7d2df"
                )
            if self._show_time:
                self._paint_badge(
                    painter,
                    x + 8,
                    y + scaled.height() - 26,
                    format_clock(self._time),
                    color="#c7d2df",
                )
        else:
            painter.setPen(QColor("#8fa3b8"))
            painter.drawText(
                area,
                Qt.AlignmentFlag.AlignCenter,
                self._message or "No picture",
            )
        painter.end()

    @staticmethod
    def _paint_badge(painter, x, y, text, *, color="#c7d2df"):
        painter.setFont(QFont("Segoe UI", 8))
        width = painter.fontMetrics().horizontalAdvance(text) + 12
        rect = QRectF(x, y, width, 18)
        painter.fillRect(rect, QColor(11, 16, 32, 195))
        painter.setPen(QColor(color))
        painter.drawText(
            rect, Qt.AlignmentFlag.AlignCenter, text
        )


class VideoPlayerPanel(QWidget):
    """Vídeo mudo con Play/Pause, barra de tiempo y comparación opcional."""

    position_changed = Signal(float)

    def __init__(
        self,
        parent=None,
        *,
        compare: bool = False,
        transform=None,
        captions: tuple[str, str] = ("Original", "Result"),
    ):
        super().__init__(parent)
        self._compare = bool(compare)
        self._transform = transform
        self._source_width = 0
        self._duration = 0.0
        self._last_frame = QImage()
        self._syncing_slider = False
        self._seek_target = 0.0
        self._was_playing = False
        self._resume_position = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        previews = QHBoxLayout()
        previews.setSpacing(8)
        self.preview = VideoPreview(
            caption=captions[0] if self._compare else "",
            minimum=(220, 230) if self._compare else (360, 300),
        )
        previews.addWidget(self.preview, 1)
        self.result = None
        if self._compare:
            self.result = VideoPreview(
                caption=captions[1], minimum=(220, 230)
            )
            previews.addWidget(self.result, 1)
        root.addLayout(previews, 1)

        transport = QHBoxLayout()
        transport.setSpacing(8)
        self.btn_play = QPushButton("Play")
        self.btn_play.setFixedWidth(76)
        self.btn_play.setToolTip("Play or pause the video. The sound stays off.")
        self.btn_play.clicked.connect(self.toggle)
        transport.addWidget(self.btn_play)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(0)
        transport.addWidget(self.slider, 1)

        self.time_label = QLabel("0:00.0 / 0:00.0")
        self.time_label.setObjectName("playerClock")
        transport.addWidget(self.time_label)
        root.addLayout(transport)

        self._seek_timer = QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(80)
        self._seek_timer.timeout.connect(self._apply_seek)

        self.player = VideoPlayer(self)
        self.player.frame_ready.connect(self._on_frame)
        self.player.position_changed.connect(self._on_position)
        self.player.duration_changed.connect(self._on_duration)
        self.player.playing_changed.connect(self._on_playing)
        self.player.error.connect(self._on_error)
        self.player.ended.connect(self._on_ended)

        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_value)

        self._apply_style()

    # ------------------------------------------------------------------ API
    def load(self, path: str, *, start: float | None = None,
             source_width: int = 0) -> None:
        self._source_width = max(1, int(source_width or 0))
        if start is None:
            start = self._resume_position
        self._resume_position = max(0.0, float(start))
        self._duration = 0.0
        self._last_frame = QImage()
        self.preview.set_message("Loading picture…")
        if self.result is not None:
            self.result.set_message("Loading picture…")
        self.player.load(path, start=self._resume_position)

    def set_transform(self, transform) -> None:
        self._transform = transform
        self.refresh_result()

    def refresh_result(self) -> None:
        if self.result is None or self._last_frame.isNull():
            return
        image = self._last_frame
        try:
            if self._transform is not None:
                image = self._transform(image)
        except Exception as exc:
            self.result.set_message(f"Preview failed: {exc}")
            return
        self.result.set_frame(image)

    def play(self) -> None:
        if self._duration > 0 and self.player.position() > self._duration - 0.2:
            self.player.seek(0)
        self.player.play()

    def pause(self) -> None:
        self.player.pause()

    def toggle(self) -> None:
        if self.player.is_playing():
            self.pause()
        else:
            self.play()

    def seek(self, seconds: float) -> None:
        self.player.seek(seconds)

    def unload(self) -> None:
        """Suelta el decodificador y recuerda dónde continuar al volver."""
        if self.player.has_source():
            self._resume_position = max(0.0, self.player.position())
        self.player.stop()
        self._duration = 0.0
        self._last_frame = QImage()

    def close_player(self) -> None:
        self.player.stop()

    def current_position(self) -> float:
        return self.player.position()

    # -------------------------------------------------------------- interno
    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QLabel#playerClock {
                color: #c7d2df; font-size: 11px;
                font-family: Consolas, monospace;
            }
            QPushButton {
                background-color: #1f2c4c; color: #e0e0e0;
                border: 1px solid #2c3e50; border-radius: 4px;
                padding: 5px 10px;
            }
            QPushButton:hover { background-color: #2c3e50; }
            QPushButton:disabled { color: #5f6f7f; }
            QSlider::groove:horizontal {
                height: 4px; background: #1f2c4c; border-radius: 2px;
            }
            QSlider::handle:horizontal {
                width: 12px; margin: -4px 0; border-radius: 6px;
                background: #00d2d3;
            }
            QSlider::sub-page:horizontal {
                background: #00d2d3; border-radius: 2px;
            }
            """
        )

    def _on_frame(self, image: QImage) -> None:
        self._last_frame = image.copy()
        self.preview.set_frame(image)
        self.refresh_result()

    def _on_position(self, seconds: float) -> None:
        if self._duration > 0:
            self.time_label.setText(
                f"{format_clock(seconds)} / {format_clock(self._duration)}"
            )
            if not self._syncing_slider:
                self._syncing_slider = True
                self.slider.setValue(
                    int(max(0.0, min(1.0, seconds / self._duration)) * 1000)
                )
                self._syncing_slider = False
        self.position_changed.emit(seconds)

    def _on_duration(self, seconds: float) -> None:
        self._duration = max(0.0, float(seconds))
        if self._duration > 0:
            self.time_label.setText(
                f"{format_clock(self.player.position())} / "
                f"{format_clock(self._duration)}"
            )

    def _on_playing(self, playing: bool) -> None:
        self.btn_play.setText("Pause" if playing else "Play")

    def _on_ended(self) -> None:
        self.btn_play.setText("Play")
        if self._duration > 0:
            self.time_label.setText(
                f"{format_clock(self._duration)} / {format_clock(self._duration)}"
            )

    def _on_error(self, message: str) -> None:
        self.preview.set_message(message)
        if self.result is not None:
            self.result.set_message(message)

    def _on_slider_pressed(self) -> None:
        self._was_playing = self.player.is_playing()
        self.player.pause()

    def _on_slider_released(self) -> None:
        self._seek_timer.stop()
        self._apply_seek()
        if self._was_playing:
            self.player.play(self._seek_target)
        self._was_playing = False

    def _on_slider_value(self, value: int) -> None:
        if self._syncing_slider or self._duration <= 0:
            return
        self._seek_target = self._duration * max(0, value) / 1000.0
        self.time_label.setText(
            f"{format_clock(self._seek_target)} / "
            f"{format_clock(self._duration)}"
        )
        self._seek_timer.start()

    def _apply_seek(self) -> None:
        self.player.seek(self._seek_target)


# ---------------------------------------------------------------------------
# Transformaciones de la vista "resultado"
# ---------------------------------------------------------------------------

def pixelate_image(image: QImage, block: int) -> QImage:
    """Misma idea que ``pixelize`` de FFmpeg: bloques cuadrados."""
    block = max(1, int(block))
    width, height = image.width(), image.height()
    if width <= 0 or height <= 0:
        return image
    small = image.scaled(
        max(1, width // block),
        max(1, height // block),
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )
    return small.scaled(
        width,
        height,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )


def blur_image(image: QImage, radius: float) -> QImage:
    """Desenfoque gaussiano sobre el fotograma reducido de la preview."""
    radius = max(0.0, float(radius))
    if radius < 0.3:
        return image
    try:
        from PIL import Image as PILImage
        from PIL import ImageFilter

        converted = image.convertToFormat(QImage.Format.Format_RGBA8888)
        width, height = converted.width(), converted.height()
        pil = PILImage.frombuffer(
            "RGBA", (width, height), bytes(converted.bits()),
            "raw", "RGBA", 0, 1,
        )
        blurred = pil.filter(ImageFilter.GaussianBlur(radius))
        result = QImage(
            blurred.tobytes(), width, height,
            QImage.Format.Format_RGBA8888,
        )
        return result.copy()
    except Exception:
        # Sin PIL (o con un formato raro): suavizado por reducción, que sigue
        # enseñando el efecto sin bloquear la reproducción.
        small = image.scaled(
            max(1, image.width() // 6),
            max(1, image.height() // 6),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        return small.scaled(
            image.size(),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
