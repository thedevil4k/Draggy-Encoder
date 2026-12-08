"""Editor de pistas de audio de la ventana principal.

Sustituye al bloque suelto de "Rename audio tracks" + "Audio Boost": ahora cada
pista del vídeo importado tiene su propia fila (como en el panel de "Add audio
tracks" de Video tools) y, debajo, sus ajustes:

* nombre que se escribe en el archivo exportado;
* Audio Boost propio (normaliza ESA pista, no todas por igual);
* ganancia propia en dB;
* los efectos avanzados de siempre (EQ, compresor, limitador) para esa pista.

Los efectos forman parte del boost de la pista: con su casilla apagada no
suenan, igual que antes (el desplegable "Avanzado" estaba dentro del Audio
Boost global). Así, abrir el editor y no tocar nada no cambia el resultado.

La configuración sale como ``audio_track_settings`` (una entrada por pista de
entrada, en el mismo orden que ffprobe) y la consumen ``src.ffmpeg.runner`` y
``src.processing.pipeline`` para construir un filtro por pista.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)

from src.ffmpeg import audio_fx
from src.ui.audio_fx_panel import AudioFxPanel


class AudioTracksPanel(QGroupBox):
    """Una fila por pista de audio y sus ajustes debajo."""

    def __init__(self, parent=None):
        super().__init__("Audio tracks", parent)
        self.setStyleSheet(
            "QGroupBox { color: #00d2d3; font-weight: bold; border: 1px solid "
            "#2c3e50; margin-top: 10px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; "
            "padding: 0 5px; }"
        )
        self._tracks: list[dict] = []
        self._current = -1
        self._loading = False
        self._enabled = True
        self._default_effects = audio_fx.default_effects()
        # En una timeline Join la salida es UNA pista mezclada: el editor
        # muestra una fila propia y guarda aquí las pistas del vídeo para
        # devolverlas al salir del modo Join.
        self._join_mode = False
        self._saved_tracks: list[dict] = []
        self._build()
        self.setVisible(False)

    # ------------------------------------------------------------------
    # Construcción
    # ------------------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        self.hint = QLabel(self._normal_hint())
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(
            "color: #7f8c9b; font-size: 10px; font-weight: normal;"
        )
        root.addWidget(self.hint)

        self.track_list = QListWidget()
        self.track_list.setObjectName("trackList")
        self.track_list.setMinimumHeight(78)
        self.track_list.currentRowChanged.connect(self._on_row_changed)
        root.addWidget(self.track_list)

        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_label = QLabel("Name")
        name_label.setMinimumWidth(64)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Keep original")
        self.name_edit.setMaxLength(200)
        self.name_edit.setToolTip(
            "Name players show for this track. It is written to the exported "
            "file as the stream title (and the MP4 handler name)."
        )
        self.name_edit.textEdited.connect(self._on_name_edited)
        name_row.addWidget(name_label)
        name_row.addWidget(self.name_edit, 1)
        root.addLayout(name_row)

        level_row = QHBoxLayout()
        level_row.setSpacing(10)
        self.boost_box = QCheckBox("Audio Boost")
        self.boost_box.setToolTip(
            "Normalizes THIS track to -16 LUFS with its own loudness "
            "measurement. The effects below change that normalization."
        )
        self.boost_box.toggled.connect(self._on_boost_toggled)
        level_row.addWidget(self.boost_box)
        level_row.addStretch(1)
        level_row.addWidget(QLabel("Gain"))
        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(-24.0, 24.0)
        self.gain_spin.setSingleStep(0.5)
        self.gain_spin.setDecimals(1)
        self.gain_spin.setValue(0.0)
        self.gain_spin.setSuffix(" dB")
        self.gain_spin.setToolTip(
            "Extra gain for this track after its boost. Works with or without "
            "Audio Boost."
        )
        self.gain_spin.valueChanged.connect(self._on_gain_changed)
        level_row.addWidget(self.gain_spin)

        self.apply_all_button = QPushButton("Apply to all tracks")
        self.apply_all_button.setToolTip(
            "Copy this track's Audio Boost, gain and effects to every other "
            "track. Names stay per-track."
        )
        self.apply_all_button.clicked.connect(self._on_apply_all)
        level_row.addWidget(self.apply_all_button)
        root.addLayout(level_row)

        # Los efectos van plegados, como el antiguo "Avanzado": el editor
        # queda compacto con nombre, boost y ganancia a la vista, y quien
        # quiera ecualizar/compirmir/limitar abre esta fila.
        self.fx_toggle = QToolButton()
        self.fx_toggle.setCheckable(True)
        self.fx_toggle.setChecked(False)
        self.fx_toggle.setArrowType(Qt.RightArrow)
        self.fx_toggle.setText("Effects (EQ, compressor, limiter)")
        self.fx_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.fx_toggle.toggled.connect(self._on_fx_toggled)
        root.addWidget(self.fx_toggle, alignment=Qt.AlignLeft)

        self.fx_panel = AudioFxPanel()
        self.fx_panel.setVisible(False)
        self.fx_panel.changed.connect(self._on_effects_changed)
        root.addWidget(self.fx_panel)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(
            "color: #00cccc; font-size: 10px; font-weight: normal;"
        )
        root.addWidget(self.status)
        self._sync_apply_all_enabled()

    # ------------------------------------------------------------------
    # Estado
    # ------------------------------------------------------------------

    def set_default_effects(self, effects) -> None:
        """Efectos de partida (los guardados en preferencias)."""
        self._default_effects = audio_fx.sanitize_effects(effects)
        for track in self._tracks:
            track["effects"] = audio_fx.sanitize_effects(self._default_effects)
        if 0 <= self._current < len(self._tracks):
            self._load_row(self._current)

    @staticmethod
    def _normal_hint() -> str:
        return (
            "Each track is processed on its own: its name, its Audio Boost, "
            "its gain and its effects. Only the tracks kept in Audio track "
            "are written; leave a name empty to keep the original."
        )

    @staticmethod
    def _join_hint() -> str:
        return (
            "The timeline joins every clip into one audio track: its Audio "
            "Boost, gain and effects apply to the whole mix."
        )

    def set_tracks(self, tracks) -> None:
        """Repuebla el editor con las pistas del vídeo importado."""
        if self._join_mode:
            # El primer clip de la timeline no decide lo que se procesa, pero
            # sus pistas son las que se muestran al salir del Join si no había
            # ninguna importada antes.
            if not self._saved_tracks:
                self._saved_tracks = self._normalize_tracks(tracks)
            return
        self._install_tracks(self._normalize_tracks(tracks))

    def _normalize_tracks(self, tracks) -> list[dict]:
        normalized = []
        for position, track in enumerate(list(tracks or [])):
            if not isinstance(track, dict):
                continue
            try:
                audio_index = int(track.get("audio_index", position))
            except (TypeError, ValueError, AttributeError):
                audio_index = position
            normalized.append({
                "audio_index": audio_index,
                "title": str(track.get("title") or "").strip(),
                "boost": False,
                "gain_db": 0.0,
                "effects": audio_fx.sanitize_effects(self._default_effects),
                "language": str(track.get("language") or "").strip(),
                "codec_name": str(track.get("codec_name") or "").strip(),
                "channels": track.get("channels"),
            })
        return normalized

    def _install_tracks(self, tracks) -> None:
        """Pone una lista de pistas ya normalizadas en la UI."""
        self._loading = True
        try:
            self.track_list.clear()
            self._tracks = list(tracks)
            for _track in self._tracks:
                self.track_list.addItem("")
            self._current = -1
            if self._tracks:
                self.track_list.setCurrentRow(0)
            else:
                self.name_edit.clear()
                self.boost_box.setChecked(False)
                self.gain_spin.setValue(0.0)
                self.fx_panel.set_effects(audio_fx.default_effects())
        finally:
            self._loading = False
        for row in range(len(self._tracks)):
            self._refresh_item(row)
        # Alto justo para las filas que hay: una lista de 2 pistas no debe
        # ocupar media ventana, y con muchas pistas hace scroll.
        self.track_list.setFixedHeight(
            min(150, max(58, len(self._tracks) * 26 + 10))
        )
        if self._tracks:
            self._load_row(0)
        self._sync_apply_all_enabled()
        self.setVisible(bool(self._tracks))

    def set_join_mode(self, enabled: bool) -> None:
        """Una timeline Join se edita como UNA pista mezclada.

        Sin vídeo importado no hay pistas que sondear y antes el editor
        desaparecía, así que no había forma de activar el Audio Boost del
        Join. En este modo siempre hay una fila, y boost/efectos/ganancia se
        aplican al mezclado completo en ``build_join_graph``.
        """
        enabled = bool(enabled)
        if enabled == self._join_mode:
            return
        if enabled:
            self._saved_tracks = [
                dict(track, effects=audio_fx.sanitize_effects(track.get("effects")))
                for track in self._tracks
            ]
            self._join_mode = True
            self.hint.setText(self._join_hint())
            # El boost global era uno solo antes del editor: si alguna pista lo
            # tenía, la timeline lo conserva. La ganancia no se hereda porque
            # era de una pista, no del mezclado.
            boosted = next(
                (track for track in self._saved_tracks if track.get("boost")),
                None,
            )
            seed_effects = (
                boosted.get("effects") if boosted else self._default_effects
            )
            self._install_tracks([{
                "audio_index": 0,
                "title": "",
                "boost": boosted is not None,
                "gain_db": 0.0,
                "effects": audio_fx.sanitize_effects(seed_effects),
                "language": "",
                "codec_name": "",
                "channels": None,
                "join": True,
            }])
        else:
            saved = self._saved_tracks
            self._saved_tracks = []
            self._join_mode = False
            self.hint.setText(self._normal_hint())
            self._install_tracks(saved)

    def set_enabled(self, enabled: bool) -> None:
        """Se apaga con Audio = No audio: no habría nada que procesar."""
        self._enabled = bool(enabled)
        self.track_list.setEnabled(self._enabled)
        self.boost_box.setEnabled(self._enabled)
        self.gain_spin.setEnabled(self._enabled)
        self.fx_toggle.setEnabled(self._enabled)
        self.fx_panel.setEnabled(self._enabled)
        self._sync_name_enabled()
        self._sync_apply_all_enabled()

    def _sync_name_enabled(self) -> None:
        """El nombre se escribe por pista; en Join hay una sola mezclada."""
        join = 0 <= self._current < len(self._tracks) and bool(
            self._tracks[self._current].get("join")
        )
        self.name_edit.setEnabled(self._enabled and not join)

    def _sync_apply_all_enabled(self) -> None:
        """Copiar a todas solo tiene sentido con varias pistas reales."""
        self.apply_all_button.setEnabled(
            self._enabled and len(self._tracks) > 1
        )

    def _on_apply_all(self) -> None:
        """Copia boost, ganancia y efectos de esta fila a todas las demás."""
        if not (0 <= self._current < len(self._tracks)):
            return
        self._store()
        source = self._tracks[self._current]
        for row, track in enumerate(self._tracks):
            if row == self._current:
                continue
            track["boost"] = bool(source["boost"])
            track["gain_db"] = float(source["gain_db"])
            track["effects"] = audio_fx.sanitize_effects(source["effects"])
            self._refresh_item(row)
        self.status.setText(
            "Applied this track's Audio Boost, gain and effects to all tracks."
        )

    def _track_text(self, row: int) -> str:
        track = self._tracks[row]
        if track.get("join"):
            parts = ["Joined timeline audio"]
        else:
            parts = [f"Track {row + 1}"]
            if track.get("language"):
                parts.append(str(track["language"]))
            if track.get("codec_name"):
                parts.append(str(track["codec_name"]).upper())
            if track.get("channels"):
                parts.append(f"{track['channels']} ch")
            if track.get("title"):
                parts.append(str(track["title"]))
        if track.get("boost"):
            parts.append("boost")
        try:
            gain = float(track.get("gain_db") or 0.0)
        except (TypeError, ValueError):
            gain = 0.0
        if abs(gain) > 1e-9:
            parts.append(f"gain {gain:+.1f} dB")
        return "  ·  ".join(parts)

    def _refresh_item(self, row: int) -> None:
        if not (0 <= row < len(self._tracks)):
            return
        item = self.track_list.item(row)
        if item is not None:
            item.setText(self._track_text(row))

    def _load_row(self, row: int) -> None:
        if not (0 <= row < len(self._tracks)):
            return
        track = self._tracks[row]
        join = bool(track.get("join"))
        self._loading = True
        try:
            self.name_edit.setText(str(track.get("title") or ""))
            self.boost_box.setChecked(bool(track.get("boost")))
            self.gain_spin.setValue(float(track.get("gain_db") or 0.0))
            self.fx_panel.set_effects(track.get("effects"))
        finally:
            self._loading = False
        self._sync_name_enabled()
        if join:
            self.name_edit.setPlaceholderText("One mixed track (no per-track name)")
            self.name_edit.setToolTip(
                "The timeline joins every clip into one audio track; there is "
                "no per-source track to name."
            )
            self.status.setText(
                "The timeline exports one mixed track: Audio Boost, gain and "
                "effects apply to the whole mix."
            )
        else:
            self.name_edit.setPlaceholderText("Keep original")
            self.name_edit.setToolTip(
                "Name players show for this track. It is written to the "
                "exported file as the stream title (and the MP4 handler name)."
            )
            self.status.setText(
                "The effects belong to this track's Audio Boost: with the box "
                "off they are not applied."
            )

    def _on_fx_toggled(self, expanded: bool) -> None:
        self.fx_panel.setVisible(bool(expanded))
        self.fx_toggle.setArrowType(
            Qt.DownArrow if expanded else Qt.RightArrow
        )

    def _on_row_changed(self, row: int) -> None:
        self._current = row
        if self._loading:
            return
        self._load_row(row)

    def _store(self) -> None:
        if self._loading or not (0 <= self._current < len(self._tracks)):
            return
        track = self._tracks[self._current]
        track["title"] = self.name_edit.text().strip()
        track["boost"] = bool(self.boost_box.isChecked())
        track["gain_db"] = float(self.gain_spin.value())
        track["effects"] = self.fx_panel.get_effects()
        self._refresh_item(self._current)

    def _on_name_edited(self, _text: str) -> None:
        self._store()

    def _on_boost_toggled(self, _checked: bool) -> None:
        self._store()

    def _on_gain_changed(self, _value: float) -> None:
        self._store()

    def _on_effects_changed(self) -> None:
        self._store()

    # ------------------------------------------------------------------
    # API para los ajustes y el render
    # ------------------------------------------------------------------

    def get_tracks(self) -> list[dict]:
        """Una entrada por pista, lista para ``audio_track_settings``."""
        return [
            {
                "audio_index": int(track.get("audio_index", position)),
                "title": str(track.get("title") or "").strip(),
                "boost": bool(track.get("boost")),
                "gain_db": float(track.get("gain_db") or 0.0),
                "effects": audio_fx.sanitize_effects(track.get("effects")),
            }
            for position, track in enumerate(self._tracks)
        ]

    def any_boost(self) -> bool:
        return any(track["boost"] for track in self.get_tracks())

    def selected_index(self) -> int:
        if 0 <= self._current < len(self._tracks):
            return int(
                self._tracks[self._current].get("audio_index", self._current)
            )
        return 0

    def selected_effects(self) -> dict:
        if 0 <= self._current < len(self._tracks):
            return audio_fx.sanitize_effects(
                self._tracks[self._current].get("effects")
            )
        return audio_fx.default_effects()

    def effects_for_global(self) -> dict:
        """Efectos del primer track con boost (compatibilidad con Join/preview)."""
        tracks = self.get_tracks()
        for track in tracks:
            if track["boost"]:
                return track["effects"]
        return tracks[0]["effects"] if tracks else audio_fx.default_effects()
