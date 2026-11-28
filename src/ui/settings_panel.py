from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.config import ASPECT_RATIOS, AUDIO_OPTIONS, FORMATS, RESOLUTIONS
from src.hardware.codecs import get_available_devices_with_codecs
from src import preferences
from src.ui.audio_fx_panel import AudioFxPanel


class SettingsPanel(QWidget):
    def __init__(self, hardware_info=None, compatible_codecs=None, parent=None):
        super().__init__(parent)
        self.hardware_info = hardware_info or {}
        self.compatible_codecs = compatible_codecs or {}
        self.available_devices = self._build_available_devices()
        self._audio_tracks = []
        self._audio_name_edits = []
        self._setup_ui()

    def refresh(self, hardware_info, compatible_codecs):
        """Reconstruye el panel con hardware/compatibilidad actualizados."""
        self.hardware_info = hardware_info or {}
        self.compatible_codecs = compatible_codecs or {}
        self.available_devices = self._build_available_devices()

        # Repoblar combo de Device
        current_device = self.device_combo.currentText()
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        for device_name in self.available_devices.keys():
            self.device_combo.addItem(device_name)
        # Intentar mantener el device seleccionado si sigue existiendo
        idx = self.device_combo.findText(current_device)
        if idx >= 0:
            self.device_combo.setCurrentIndex(idx)
        self.device_combo.blockSignals(False)
        self._on_device_changed()


    def _build_available_devices(self):
        """Construye el mapa de dispositivos/codecs filtrado por compatibilidad con FFmpeg."""
        devices = get_available_devices_with_codecs(self.hardware_info)
        if not self.compatible_codecs:
            return devices

        filtered = {}
        # Mapear nombres de device a familia para buscar en compatible_codecs
        family_map = {
            "CPU": "CPU",
            "NVIDIA GPU": "NVIDIA GPU",
            "AMD GPU": "AMD GPU",
            "Intel GPU": "Intel GPU",
        }
        for device_name, codecs in devices.items():
            family = None
            for key in family_map:
                if device_name.startswith(key):
                    family = family_map[key]
                    break
            if not family:
                filtered[device_name] = codecs
                continue

            allowed = set()
            for family_name in [family, device_name]:
                for codec_id, codec_name in self.compatible_codecs.get(family_name, []):
                    allowed.add(codec_id)

            filtered_codecs = [(cid, cname) for cid, cname in codecs if cid in allowed]
            if filtered_codecs:
                filtered[device_name] = filtered_codecs
        return filtered

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        group = QGroupBox("Compression Settings")
        group.setStyleSheet(
            "QGroupBox { color: #00d2d3; font-weight: bold; border: 1px solid #2c3e50; margin-top: 10px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }"
        )
        grid = QGridLayout(group)
        grid.setColumnStretch(1, 1)
        grid.setSpacing(8)

        # Mode
        self.mode_label = QLabel("Mode")
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Target Bitrate (kbps)", "Target File Size (MB)"])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        grid.addWidget(self.mode_label, 0, 0)
        grid.addWidget(self.mode_combo, 0, 1)

        # Bitrate / Target size
        self.value_label = QLabel("Bitrate (kbps)")
        self.value_spin = QSpinBox()
        self.value_spin.setRange(100, 100000)
        self.value_spin.setValue(1500)
        self.value_slider = QSlider(Qt.Orientation.Horizontal)
        self.value_slider.setRange(100, 50000)
        self.value_slider.setValue(1500)
        self.value_slider.valueChanged.connect(self.value_spin.setValue)
        self.value_spin.valueChanged.connect(self.value_slider.setValue)

        value_layout = QHBoxLayout()
        value_layout.addWidget(self.value_spin)
        value_layout.addWidget(self.value_slider)
        grid.addWidget(self.value_label, 1, 0)
        grid.addLayout(value_layout, 1, 1)

        self.original_bitrate_label = QLabel("Original video bitrate: -")
        self.original_bitrate_label.setStyleSheet("color: #5f6f7f; font-size: 10px;")
        grid.addWidget(self.original_bitrate_label, 2, 1)

        self.ai_bitrate_label = QLabel("")
        self.ai_bitrate_label.setStyleSheet("color: #00cccc; font-size: 10px;")
        grid.addWidget(self.ai_bitrate_label, 3, 1)

        # Output Name
        self.output_name_label = QLabel("Output Name")
        self.output_name_edit = QLineEdit()
        self.output_name_edit.setPlaceholderText("Leave empty for original name")
        grid.addWidget(self.output_name_label, 4, 0)
        grid.addWidget(self.output_name_edit, 4, 1)

        # Resolution
        self.resolution_label = QLabel("Resolution")
        self.resolution_combo = QComboBox()
        for key, text in RESOLUTIONS:
            self.resolution_combo.addItem(text, key)
        grid.addWidget(self.resolution_label, 5, 0)
        grid.addWidget(self.resolution_combo, 5, 1)

        # Aspect ratio
        self.aspect_label = QLabel("Aspect Ratio")
        self.aspect_combo = QComboBox()
        for key, text in ASPECT_RATIOS:
            self.aspect_combo.addItem(text, key)
        self.aspect_combo.setToolTip(
            "Keep source aspect ratio exports the video with the same shape "
            "it has on the source (anamorphic pixels included).\n"
            "Any other ratio keeps the image undistorted and pads it with "
            "black bars to reach the ratio you pick."
        )
        grid.addWidget(self.aspect_label, 6, 0)
        grid.addWidget(self.aspect_combo, 6, 1)

        # Device
        self.device_label = QLabel("Device")
        self.device_combo = QComboBox()
        for device_name in self.available_devices.keys():
            self.device_combo.addItem(device_name)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        grid.addWidget(self.device_label, 7, 0)
        grid.addWidget(self.device_combo, 7, 1)

        # Codec
        self.codec_label = QLabel("Codec")
        self.codec_combo = QComboBox()
        grid.addWidget(self.codec_label, 8, 0)
        grid.addWidget(self.codec_combo, 8, 1)

        # Export format
        self.format_label = QLabel("Export")
        self.format_combo = QComboBox()
        for key, text in FORMATS:
            self.format_combo.addItem(text, key)
        grid.addWidget(self.format_label, 9, 0)
        grid.addWidget(self.format_combo, 9, 1)

        # Audio
        self.audio_label = QLabel("Audio")
        self.audio_combo = QComboBox()
        for key, text in AUDIO_OPTIONS:
            self.audio_combo.addItem(text, key)
        self.audio_combo.currentIndexChanged.connect(self._on_audio_changed)
        grid.addWidget(self.audio_label, 10, 0)
        grid.addWidget(self.audio_combo, 10, 1)

        # Audio track (the ordinal is used with FFmpeg's 0:a:N mapping).
        # It stays hidden until an imported video has at least one audio
        # stream, so files without audio do not get an irrelevant control.
        self.audio_track_label = QLabel("Audio track")
        self.audio_track_combo = QComboBox()
        self.audio_track_combo.setToolTip(
            "Choose which audio track to keep when exporting the video."
        )
        self.audio_track_label.setVisible(False)
        self.audio_track_combo.setVisible(False)
        grid.addWidget(self.audio_track_label, 11, 0)
        grid.addWidget(self.audio_track_combo, 11, 1)

        # Nombres de las pistas de audio del vídeo importado. La casilla
        # despliega una línea editable por pista; los campos vacíos conservan
        # el título original y los nombres se escriben en el archivo exportado.
        self.audio_names_check = QCheckBox("Rename audio tracks")
        self.audio_names_check.setToolTip(
            "Give a name to each audio track of this video. The name is "
            "written to the exported file; leave a field empty to keep the "
            "original title."
        )
        self.audio_names_check.setVisible(False)
        self.audio_names_check.toggled.connect(self._on_audio_names_toggled)
        grid.addWidget(self.audio_names_check, 12, 0, 1, 2)

        self.audio_names_box = QWidget()
        names_layout = QVBoxLayout(self.audio_names_box)
        names_layout.setContentsMargins(0, 0, 0, 0)
        names_layout.setSpacing(4)
        self.audio_names_form = QFormLayout()
        self.audio_names_form.setContentsMargins(0, 0, 0, 0)
        self.audio_names_form.setSpacing(4)
        self.audio_names_form.setLabelAlignment(Qt.AlignLeft)
        names_layout.addLayout(self.audio_names_form)
        names_hint = QLabel(
            "Leave a name empty to keep the original. Names are written to "
            "the exported file."
        )
        names_hint.setWordWrap(True)
        names_hint.setStyleSheet("color: #5f6f7f; font-size: 10px;")
        names_layout.addWidget(names_hint)
        self.audio_names_box.setVisible(False)
        grid.addWidget(self.audio_names_box, 13, 0, 1, 2)

        # Audio boost
        self.audio_boost_check = QCheckBox("Audio Boost (normalize volume)")
        self.audio_boost_check.setChecked(False)
        grid.addWidget(self.audio_boost_check, 14, 1)

        # Desplegable de Audio Boost avanzado. Va en la misma fila que la
        # casilla (a su izquierda), cerrado por defecto: el usuario que solo
        # quiere el boost rápido no ve nada más y el resultado es idéntico
        # al de siempre.
        self.audio_fx_toggle = QToolButton()
        self.audio_fx_toggle.setCheckable(True)
        self.audio_fx_toggle.setChecked(False)
        self.audio_fx_toggle.setArrowType(Qt.RightArrow)
        self.audio_fx_toggle.setText("Avanzado")
        self.audio_fx_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.audio_fx_toggle.setToolTip(
            "Abrir para ajustar ecualización, compresión del rango dinámico\n"
            "y limitación de picos. Sin tocar nada aquí, el boost se aplica\n"
            "igual que siempre."
        )
        grid.addWidget(self.audio_fx_toggle, 14, 0, alignment=Qt.AlignLeft)

        self.audio_fx_panel = AudioFxPanel()
        self.audio_fx_panel.setVisible(False)
        grid.addWidget(self.audio_fx_panel, 15, 0, 1, 2)

        self.audio_fx_toggle.toggled.connect(self._on_audio_fx_toggle_clicked)
        self.audio_fx_panel.changed.connect(self._on_audio_fx_changed)

        # Trim
        self.trim_check = QCheckBox("Trim (only export a portion of the video)")
        self.trim_check.toggled.connect(self._on_trim_toggled)
        grid.addWidget(self.trim_check, 15, 1)

        self.start_edit = QLineEdit("00:00:00")
        self.end_edit = QLineEdit("00:00:00")
        self.start_edit.setEnabled(False)
        self.end_edit.setEnabled(False)
        trim_layout = QHBoxLayout()
        trim_layout.addWidget(QLabel("Start"))
        trim_layout.addWidget(self.start_edit)
        trim_layout.addWidget(QLabel("End"))
        trim_layout.addWidget(self.end_edit)
        grid.addLayout(trim_layout, 16, 1)

        # Velocidad GPU: NVENC p1 + ULL. Solo afecta a codecs *_nvenc; en CPU
        # o en AMD/Intel no cambia nada. Activado por defecto porque el uso
        # típico de la app es exprimir la GPU, y se puede desactivar para
        # recuperar el preset de calidad si el bitrate se queda corto.
        self.gpu_fast_check = QCheckBox("Maximum GPU speed (NVENC p1/ULL)")
        self.gpu_fast_check.setChecked(True)
        self.gpu_fast_check.setToolTip(
            "Use NVIDIA's fastest NVENC preset (p1 + ultra low latency).\n"
            "Faster renders; at the same bitrate the image may look a bit\n"
            "softer than the default preset. Uncheck for maximum quality."
        )
        grid.addWidget(self.gpu_fast_check, 17, 1)

        layout.addWidget(group)
        layout.addStretch()

        self._on_device_changed()
        self._on_mode_changed()

    def _on_mode_changed(self):
        self.value_spin.valueChanged.disconnect(self.value_slider.setValue)
        self.value_slider.valueChanged.disconnect(self.value_spin.setValue)
        mode = self.mode_combo.currentText()
        if "Bitrate" in mode:
            self.value_label.setText("Bitrate (kbps)")
            self.value_spin.setRange(100, 100000)
            self.value_spin.setValue(1500)
            self.value_slider.setRange(100, 50000)
            self.value_slider.setValue(1500)
        else:
            self.value_label.setText("Target Size (MB)")
            self.value_spin.setRange(1, 100000)
            self.value_spin.setValue(500)
            self.value_slider.setRange(1, 10000)
            self.value_slider.setValue(500)
        self.value_spin.valueChanged.connect(self.value_slider.setValue)
        self.value_slider.valueChanged.connect(self.value_spin.setValue)

    def _on_device_changed(self):
        device = self.device_combo.currentText()
        self.codec_combo.clear()
        for codec_id, codec_name in self.available_devices.get(device, []):
            self.codec_combo.addItem(codec_name, codec_id)

    def _on_audio_changed(self):
        # Audio Boost can be applied whenever we are going to re-encode audio.
        # It is disabled only when audio is completely disabled (-an).
        audio = self.audio_combo.currentData()
        self.audio_boost_check.setEnabled(audio != "noaudio")
        if audio == "noaudio":
            # Sin audio no hay nada que boostear ni que procesar: se cierra el
            # desplegable para no ofrecer controles que no harían nada.
            self.audio_fx_toggle.setChecked(False)
            self._on_audio_fx_toggled(False)
        self.audio_fx_toggle.setEnabled(audio != "noaudio")
        self._refresh_audio_track_enabled()

    def _on_audio_fx_toggled(self, expanded):
        """Muestra/oculta el bloque avanzado y actualiza la flecha."""
        self.audio_fx_panel.setVisible(bool(expanded))
        self.audio_fx_toggle.setArrowType(
            Qt.DownArrow if expanded else Qt.RightArrow
        )

    def _on_audio_fx_changed(self):
        """Persiste la configuración de efectos (merge: no pisa otras claves)."""
        try:
            preferences.set("audio_fx", self.audio_fx_panel.get_effects())
        except Exception:
            pass

    def restore_audio_fx(self):
        """Carga los efectos guardados y abre el bloque si había algo activo.

        Se llama al construir la ventana. Si el usuario dejó el desplegable
        abierto, se vuelve a abrir para que no pierda de vista sus ajustes.
        """
        try:
            saved = preferences.get("audio_fx", None)
            expanded = bool(preferences.get("audio_fx_expanded", False))
        except Exception:
            saved, expanded = None, False
        if saved:
            # Sin emitir: la restauración no debe reescribir preferencias.
            self.audio_fx_panel.set_effects(saved)
        self.audio_fx_toggle.setChecked(expanded)
        self._on_audio_fx_toggled(expanded)
        self._on_audio_changed()

    def _on_audio_fx_toggle_clicked(self, checked):
        self._on_audio_fx_toggled(checked)
        try:
            preferences.set("audio_fx_expanded", bool(checked))
        except Exception:
            pass

    def _on_audio_names_toggled(self, checked):
        """Muestra/oculta las líneas de nombre de las pistas."""
        self.audio_names_box.setVisible(bool(checked))
        if checked and self._audio_name_edits:
            self._audio_name_edits[0].setFocus()

    def _refresh_audio_track_enabled(self):
        has_tracks = self.audio_track_combo.count() > 0
        audio_enabled = self.audio_combo.currentData() != "noaudio"
        self.audio_track_combo.setEnabled(has_tracks and audio_enabled and self.audio_track_combo.count() > 1)

    def set_audio_tracks(self, tracks):
        """Populate the audio-track selector from FFprobe metadata.

        ``audio_index`` is the ordinal among audio streams, not FFmpeg's
        global stream number; this is exactly what ``0:a:N`` expects and is
        stable when a file also contains subtitles/data streams.
        """
        tracks = list(tracks or [])
        self._audio_tracks = tracks
        # Una fila editable por pista. El título actual queda relleno para
        # poder corregirlo; dejarlo vacío significa conservar el original.
        while self.audio_names_form.rowCount():
            self.audio_names_form.removeRow(0)
        self._audio_name_edits = []
        for position, track in enumerate(tracks):
            if not isinstance(track, dict):
                continue
            try:
                audio_index = int(track.get("audio_index", position))
            except (TypeError, ValueError, AttributeError):
                audio_index = position
            bits = [f"Track {audio_index + 1}"]
            language = str(track.get("language") or "").strip()
            codec = str(track.get("codec_name") or "").strip()
            channels = track.get("channels")
            if language:
                bits.append(language)
            if codec:
                bits.append(codec.upper())
            if channels:
                bits.append(f"{channels} ch")
            edit = QLineEdit(str(track.get("title") or "").strip())
            edit.setPlaceholderText("Keep original")
            edit.setMaxLength(200)
            self.audio_names_form.addRow(" — ".join(bits), edit)
            self._audio_name_edits.append(edit)
        previous = self.audio_track_combo.currentData()
        self.audio_track_combo.blockSignals(True)
        self.audio_track_combo.clear()
        # Con varias pistas ofrecemos conservarlas TODAS (MP4/MKV/MOV admiten
        # múltiples pistas de audio). data=-1 es el sentinel de "keep all".
        if len(tracks) >= 2:
            self.audio_track_combo.addItem(
                f"Keep all audio tracks ({len(tracks)})", -1
            )
        for position, track in enumerate(tracks):
            try:
                audio_index = int(track.get("audio_index", position))
            except (TypeError, ValueError, AttributeError):
                audio_index = position
            bits = [f"Track {audio_index + 1}"]
            language = str(track.get("language") or "").strip()
            title = str(track.get("title") or "").strip()
            codec = str(track.get("codec_name") or "").strip()
            channels = track.get("channels")
            if language:
                bits.append(language)
            if title:
                bits.append(title)
            if codec:
                bits.append(codec.upper())
            if channels:
                bits.append(f"{channels} ch")
            self.audio_track_combo.addItem(" — ".join(bits), audio_index)
        if previous is not None:
            target = self.audio_track_combo.findData(previous)
        else:
            # Sin selección previa: con varias pistas conservar TODAS por defecto.
            target = 0 if len(tracks) >= 2 else (0 if tracks else -1)
        if target < 0:
            target = 0 if tracks else -1
        self.audio_track_combo.setCurrentIndex(target)
        self.audio_track_combo.blockSignals(False)
        visible = bool(tracks)
        self.audio_track_label.setVisible(visible)
        self.audio_track_combo.setVisible(visible)
        # Cada importación empieza con el renombrado cerrado; los nombres
        # anteriores no se arrastran a otro vídeo.
        self.audio_names_check.blockSignals(True)
        self.audio_names_check.setChecked(False)
        self.audio_names_check.blockSignals(False)
        self.audio_names_check.setVisible(visible)
        self.audio_names_box.setVisible(False)
        self._refresh_audio_track_enabled()

    def _on_trim_toggled(self, checked):
        self.start_edit.setEnabled(checked and not getattr(self, "_join_mode", False))
        self.end_edit.setEnabled(checked and not getattr(self, "_join_mode", False))

    def set_join_mode(self, enabled: bool):
        """Con una timeline activa el trim es POR CLIP: el global se apaga.

        Dejarlo activo aplicaría un segundo recorte sobre la unión ya
        montada, que es justo lo contrario de lo que el usuario configuró.
        """
        self._join_mode = bool(enabled)
        if enabled and self.trim_check.isChecked():
            self.trim_check.setChecked(False)
        self.trim_check.setEnabled(not enabled)
        self.start_edit.setEnabled(False)
        self.end_edit.setEnabled(False)
        if enabled:
            self.trim_check.setToolTip(
                "Join videos is active: each clip has its own trim in the "
                "Join dialog. Disable the timeline to use the global trim."
            )
        else:
            self.trim_check.setToolTip("")
            self._on_trim_toggled(self.trim_check.isChecked())

    def set_original_bitrate(self, bitrate_text):
        self.original_bitrate_label.setText(f"Original video bitrate: {bitrate_text}")

    def set_ai_bitrate(self, text):
        self.ai_bitrate_label.setText(text)

    def get_settings(self):
        track_titles = []
        if self.audio_names_check.isChecked():
            track_titles = [
                edit.text().strip() for edit in self._audio_name_edits
            ]
        return {
            "mode": self.mode_combo.currentText(),
            "bitrate": self.value_spin.value(),
            "target_size_mb": self.value_spin.value(),
            "output_name": self.output_name_edit.text().strip(),
            "resolution": self.resolution_combo.currentData(),
            "aspect": self.aspect_combo.currentData(),
            "device": self.device_combo.currentText(),
            "codec": self.codec_combo.currentData(),
            "format": self.format_combo.currentData(),
            "audio": self.audio_combo.currentData(),
            "audio_boost": self.audio_boost_check.isChecked(),
            "audio_fx": self.audio_fx_panel.get_effects(),
            "audio_stream_index": self.audio_track_combo.currentData(),
            "audio_stream_label": self.audio_track_combo.currentText(),
            "audio_track_titles": track_titles,
            "trim": self.trim_check.isChecked(),
            "start_time": self.start_edit.text() if self.trim_check.isChecked() else None,
            "end_time": self.end_edit.text() if self.trim_check.isChecked() else None,
            "gpu_fast": self.gpu_fast_check.isChecked(),
        }

    def set_device(self, device_name):
        # Buscar un device que contenga el nombre recomendado (CPU, NVIDIA, AMD, Intel)
        for i in range(self.device_combo.count()):
            text = self.device_combo.itemText(i)
            if device_name in text:
                self.device_combo.setCurrentIndex(i)
                return
        # Fallback al primero
        if self.device_combo.count() > 0:
            self.device_combo.setCurrentIndex(0)

    def set_codec(self, codec_id):
        """Selecciona el codec por ID (data del QComboBox). Idempotente.

        Llamado por ``MainWindow`` cuando hay una preferencia ``last_codec``
        vigente y queremos restaurar el codec seleccionado en sesiones
        previas. Si el codec ya no existe en la familia del device actual
        (p. ej. cambio de GPU con drivers actualizados), no hace nada y
        deja el primer codec disponible de la familia.
        """
        if not codec_id:
            return
        for i in range(self.codec_combo.count()):
            if self.codec_combo.itemData(i) == codec_id:
                self.codec_combo.setCurrentIndex(i)
                return
        # No encontrado: no tocamos el indice. El codec actual (que
        # ``_on_device_changed`` dejo seleccionado) sigue siendo valido
        # y no es invasivo sobrescribir con el primero.
        return
