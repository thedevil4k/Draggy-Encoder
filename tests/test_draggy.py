"""End-to-end regression suite for the Draggy-Encoder AI/runtime fixes.

Covers the four guarantees requested:

1. AI Engines install detection honest about disk state + KIND_MODEL rows
   kept out of the "Runtimes & Binaries" tab.
2. Veraz runtime detection: version guard on the local store, no false
   "INSTALLED" from empty namespace packages, separated torch / onnx
   installers, and pip failures that surface the real pip output.
3. UI responsiveness: the DependenciesDialog lays out at small/large sizes
   and switches tabs without crashing.
4. GPU-accelerated rescale + compress: a dummy clip is downscaled to a
   target height and encoded with h264_nv2 (skipped if no NVENC).

Run with:  python -m pytest tests/test_draggy.py -v
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def isolated_engines_state(tmp_path, monkeypatch):
    """Point engines.json AND the models dir at temp space; start clean."""
    import src.ai.engines_state as es
    import src.ai.registry as reg

    monkeypatch.setattr(es, "get_session_dir", lambda: str(tmp_path))
    # Make engine folders live under tmp so tests never touch bin/models.
    monkeypatch.setattr(reg, "get_models_dir", lambda: str(tmp_path / "models"))
    es.reset_all()
    yield tmp_path
    es.reset_all()


@pytest.fixture(scope="session")
def capture_screenshots_module():
    """Carga packaging/linux/capture_screenshots.py como módulo por su ruta.

    Cargar por ruta con importlib evita la colisión con el paquete
    ``packaging`` de site-packages: ``import packaging.linux...`` podría
    resolver al paquete instalado (paquete regular gana a namespace) y
    fallar con ModuleNotFoundError. El módulo expone ``__file__`` (la ruta
    real del script) y ``main()`` para las pruebas en proceso.

    Es ``session``-scoped y se registra en ``sys.modules``: la carga (que
    importa PySide6, ~3-5s) ocurre UNA vez por suite, no una por test.
    """
    import importlib.util

    name = "capture_screenshots_under_test"
    if name in sys.modules:
        return sys.modules[name]

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_path = os.path.join(
        repo_root, "packaging", "linux", "capture_screenshots.py"
    )
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _current_cp_tag():
    return "cp%d%d-cp%d%d-win_amd64" % (
        sys.version_info.major, sys.version_info.minor,
        sys.version_info.major, sys.version_info.minor,
    )


def _foreign_cp_tag():
    """Stable incompatible tag independent of the Python running pytest."""
    return "cp999-cp999-win_amd64"


# ==--------------------------------------------------------------------==
# 1. AI Engines install detection
# ==--------------------------------------------------------------------==

def test_mark_installed_persists_and_get_state_reads_it(isolated_engines_state):
    from src.ai.engines_state import mark_installed, get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-realesrgan-x4plus"
    target = get_engine_dir(eid)
    os.makedirs(target, exist_ok=True)
    open(os.path.join(target, "README.md"), "w").close()  # sentinel
    open(os.path.join(target, "RealESRGAN_x4plus.pth"), "w").close()  # pesos

    ok = mark_installed(eid, install_path=target)
    assert ok is True

    st = get_state(eid)
    assert st["installed"] is True
    assert st["install_path"] == target
    assert st["last_error"] is None


def test_get_state_clears_phantom_installed_when_dir_gone(isolated_engines_state):
    """The honest-on-disk sensor must clear stale 'installed' flags."""
    import src.ai.engines_state as es
    from src.ai.engines_state import mark_installed, get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-realesrgan-x4plus"
    target = get_engine_dir(eid)
    os.makedirs(target, exist_ok=True)
    open(os.path.join(target, "README.md"), "w").close()
    open(os.path.join(target, "RealESRGAN_x4plus.pth"), "w").close()
    mark_installed(eid, install_path=target)
    assert get_state(eid)["installed"] is True

    # User deletes the model folder by hand -> phantom INSTALLED bug.
    shutil.rmtree(target)
    st = get_state(eid)
    assert st["installed"] is False
    assert st["enabled"] is False
    # The breadcrumb is persisted to disk.
    raw = es._load().get("engines", {}).get(eid, {})
    assert "missing" in (raw.get("last_error") or "").lower()


def test_get_state_invalidates_code_only_install(isolated_engines_state):
    """A git clone of a code-only repo (the old OmniSR failure mode: source
    files, no weights) creates the folder but must NOT count as installed."""
    import src.ai.engines_state as es
    from src.ai.engines_state import mark_installed, get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-omnisr-x4"
    target = get_engine_dir(eid)
    os.makedirs(os.path.join(target, "components"), exist_ok=True)
    for f in ("README.md", "train.py", "test.py", "components/OmniSR.py"):
        open(os.path.join(target, f), "w").close()
    mark_installed(eid, install_path=target)

    st = get_state(eid)
    assert st["installed"] is False
    assert st["enabled"] is False
    raw = es._load().get("engines", {}).get(eid, {})
    assert "no weight" in (raw.get("last_error") or "").lower()


def test_get_state_keeps_installed_when_weights_in_subdir(isolated_engines_state):
    """HF repos may store weights in subfolders; the weight sensor must walk."""
    from src.ai.engines_state import mark_installed, get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-realesrgan-x4plus"
    target = get_engine_dir(eid)
    os.makedirs(os.path.join(target, "weights"), exist_ok=True)
    open(os.path.join(target, "weights", "model.safetensors"), "w").close()
    mark_installed(eid, install_path=target)

    assert get_state(eid)["installed"] is True


def test_engines_state_load_cache_stays_fresh_and_returns_copies(isolated_engines_state):
    """The mtime-keyed load cache must serve fresh data after external
    edits to engines.json and never hand out a mutable shared object."""
    import json
    import src.ai.engines_state as es

    p = es._path()
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "engines": {"x": {"installed": False}}}, f)

    assert es._load()["engines"]["x"]["installed"] is False

    # Mutating a returned payload must not poison the cache.
    d = es._load()
    d["engines"]["mutated"] = {}
    assert "mutated" not in es._load()["engines"]

    # External edit (new mtime) -> cache invalidates.
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "engines": {"x": {"installed": True}}}, f)
    os.utime(p, (os.path.getmtime(p) + 5,) * 2)
    assert es._load()["engines"]["x"]["installed"] is True


def test_archive_extraction_rejects_path_traversal(tmp_path):
    """Downloaded archives must not write outside their extraction root."""
    from src.ffmpeg.downloader import _safe_extract_zip

    archive_path = tmp_path / "malicious.zip"
    outside = tmp_path / "escaped.txt"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escaped.txt", "owned")
    extract_dir = tmp_path / "extract"
    extract_dir.mkdir()
    with zipfile.ZipFile(archive_path, "r") as archive:
        with pytest.raises(RuntimeError, match="Unsafe archive member"):
            _safe_extract_zip(archive, str(extract_dir))
    assert not outside.exists()


def test_benchmark_cache_invalidates_when_model_changes(isolated_engines_state, tmp_path):
    """A cached timing is not reused after its weight file changes."""
    import src.ai.engines_state as es

    model = tmp_path / "model.pth"
    model.write_bytes(b"first")
    stat = model.stat()
    entry = {
        "ms_per_frame": 3.0,
        "model_fingerprint": {
            "path": os.path.abspath(model),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
    }
    assert es.set_backend_benchmark("upscale-realesrgan-x4plus", "torch", entry)
    assert es.get_backend_benchmarks("upscale-realesrgan-x4plus")["torch"]

    model.write_bytes(b"changed weights")
    os.utime(model, (model.stat().st_atime, model.stat().st_mtime + 2))
    assert es.get_backend_benchmarks("upscale-realesrgan-x4plus")["torch"] is None


def test_legacy_fsr_engines_are_not_catalogued_or_dispatchable():
    from src.ai.inference import create_inference_engine
    from src.ai.registry import CATALOG_BY_ID

    for eid in (
        "upscale-fsr-2x",
        "upscale-fsr-3x",
        "upscale-fsr-4x",
        "upscale-fsr-2x-v2",
        "upscale-fsr-3x-v2",
        "upscale-fsr-4x-v2",
    ):
        assert eid not in CATALOG_BY_ID
        with pytest.raises(RuntimeError):
            create_inference_engine(eid, "")


def test_get_model_path_torch_picks_engine_matching_file(isolated_engines_state):
    """With several .pth files in the repo dir, the file matching the engine
    id wins. The old 'first in listing order' picked AI-Forever_x2plus.pth
    (a 12-channel RRDBNet) and crashed the render with 'Expected: 12'."""
    from src.ai.inference import get_model_path
    from src.ai.engines_state import mark_installed
    from src.ai.registry import get_engine_dir

    eid = "upscale-realesr-animevideov3"
    target = get_engine_dir(eid)
    os.makedirs(target, exist_ok=True)
    for f in ("AI-Forever_x2plus.pth", "RealESRGAN_x4plus.pth", "realesr-animevideov3.pth"):
        open(os.path.join(target, f), "w").close()
    mark_installed(eid, install_path=target)

    got = get_model_path(eid, "torch")
    assert got == os.path.join(target, "realesr-animevideov3.pth")


def test_get_model_path_torch_tie_breaks_to_exact_match(isolated_engines_state):
    """realesr-general-x4v3 vs realesr-general-wdn-x4v3: the exact engine
    match must win over the alphabetically-first lookalike."""
    from src.ai.inference import get_model_path
    from src.ai.engines_state import mark_installed
    from src.ai.registry import get_engine_dir

    eid = "upscale-realesr-general-x4v3"
    target = get_engine_dir(eid)
    os.makedirs(target, exist_ok=True)
    for f in ("realesr-general-wdn-x4v3.pth", "realesr-general-x4v3.pth"):
        open(os.path.join(target, f), "w").close()
    mark_installed(eid, install_path=target)

    got = get_model_path(eid, "torch")
    assert got == os.path.join(target, "realesr-general-x4v3.pth")


def test_get_model_path_torch_none_when_no_weights(isolated_engines_state):
    from src.ai.inference import get_model_path
    from src.ai.engines_state import mark_installed
    from src.ai.registry import get_engine_dir

    eid = "upscale-omnisr-x4"
    target = get_engine_dir(eid)
    os.makedirs(target, exist_ok=True)
    mark_installed(eid, install_path=target)

    assert get_model_path(eid, "torch") is None


def test_get_state_heals_legacy_lowercase_install_path(isolated_engines_state):
    """install_path stored with wrong casing is rewritten to the canonical
    registry path. Windows tolerates it; Linux (case-sensitive) would
    report 'Model folder missing on disk' forever."""
    import src.ai.engines_state as es
    from src.ai.engines_state import get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-realcugan-pro"
    canonical = get_engine_dir(eid)
    os.makedirs(canonical, exist_ok=True)
    open(os.path.join(canonical, "Real_CUGAN_pro.pth"), "w").close()
    legacy = canonical.replace("Upscale", "upscale")
    es.patch(eid, installed=True, install_path=legacy)

    st = get_state(eid)
    assert st["installed"] is True
    assert st["install_path"] == canonical
    raw = es._load()["engines"][eid]
    assert raw["install_path"] == canonical


def test_create_inference_engine_catalog_id_falls_back_to_pytorch(tmp_path, monkeypatch):
    """A catalog engine id + .pth must never raise 'Unknown inference
    engine': it tries the PyTorch engine as the last resort.

    Se fuerza el camino LOCAL (``DRAGGY_AI_HOST=off``): por defecto la
    fábrica delega en el host de IA, que corre en OTRO proceso y por eso no
    ve este doble. La ruta del host tiene sus propias pruebas en
    tests/test_ai_host.py (routing, fidelidad y degradación).
    """
    import src.ai.inference as inf

    monkeypatch.setenv("DRAGGY_AI_HOST", "off")
    pth = tmp_path / "model.pth"
    pth.write_bytes(b"fake")

    class _FakeTorch:
        def __init__(self, model_path, engine_id):
            self.model_path = model_path
            self.engine_id = engine_id
            self._loaded = True

        def load(self):
            return True

    monkeypatch.setattr(inf, "PyTorchInferenceEngine", _FakeTorch)
    eng = inf.create_inference_engine("upscale-realesr-animevideov3", str(pth))
    assert isinstance(eng, _FakeTorch)


def test_create_inference_engine_catalog_id_without_model_raises_clear_error(monkeypatch):
    """No model file -> a clear RuntimeError, not the misleading
    'Unknown inference engine' message."""
    import src.ai.inference as inf

    with pytest.raises(RuntimeError) as ei:
        inf.create_inference_engine("upscale-realesr-animevideov3", "")
    assert "Could not load inference engine" in str(ei.value)
    assert "Unknown inference engine" not in str(ei.value)


def _inject_local_store():
    """Point sys.path at the app's local runtime store (bin/runtimes/
    ai_modules) so torch/onnxruntime resolve here just like in the app."""
    store = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "bin", "runtimes", "ai_modules",
    )
    if os.path.isdir(store) and store not in sys.path:
        sys.path.insert(0, store)
    return store


@pytest.fixture()
def local_store_runtime():
    """Import torch/onnxruntime from the app store for the duration of the
    test. Only ``onnxruntime`` is evicted afterwards (torch is NOT evicted:
    re-importing torch in the same process corrupts its C internals with
    '_has_torch_function already has a docstring'). Later find_spec-based
    tests already guard torch with ``_evicted_module``."""
    store = _inject_local_store()
    yield store
    sys.path[:] = [p for p in sys.path if p != store]
    sys.modules.pop("onnxruntime", None)


def test_convert_pth_to_onnx_skips_multichannel_models(tmp_path, local_store_runtime):
    """convert_pth_to_onnx must refuse models whose input channels != 3
    instead of producing an ONNX that crashes mid-render."""
    torch = pytest.importorskip("torch")
    from src.ai.architectures import SRVGGNetCompact
    from src.ai.inference import convert_pth_to_onnx

    m = SRVGGNetCompact(num_in_ch=12, num_out_ch=12, num_feat=4, num_conv=2, upscale=4)
    pth = tmp_path / "bad12ch.pth"
    torch.save(m.state_dict(), pth)

    assert convert_pth_to_onnx(str(pth)) is None
    assert not (tmp_path / "bad12ch.onnx").exists()


def test_onnx_engine_rejects_12ch_model(tmp_path, local_store_runtime):
    """ONNX models with a fixed input channel != 3 are refused at load(),
    not half-way through a render."""
    torch = pytest.importorskip("torch")
    from src.ai.architectures import SRVGGNetCompact
    from src.ai.inference import ONNXRUNTIMEInferenceEngine

    m = SRVGGNetCompact(num_in_ch=12, num_out_ch=12, num_feat=4, num_conv=2, upscale=4)
    m.eval()
    onnx_path = tmp_path / "bad12ch.onnx"
    torch.onnx.export(
        m, torch.randn(1, 12, 64, 64), str(onnx_path), opset_version=18,
        input_names=["input"], output_names=["output"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
        dynamo=False,  # exporter legacy (mismo camino que convert_pth_to_onnx_ex)
    )

    eng = ONNXRUNTIMEInferenceEngine(str(onnx_path), "onnxruntime")
    assert eng.load() is False


def test_srvgg_convert_load_process_end_to_end(tmp_path, local_store_runtime):
    """3-channel SRVGG round-trip mirroring the animevideov3 flow:
    convert .pth -> .onnx, load the ONNX engine, process a real frame."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from src.ai.architectures import SRVGGNetCompact
    from src.ai.inference import convert_pth_to_onnx, create_inference_engine

    m = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=8, num_conv=2, upscale=4)
    pth = tmp_path / "good3ch.pth"
    torch.save(m.state_dict(), pth)

    onnx_path = convert_pth_to_onnx(str(pth))
    assert onnx_path and os.path.exists(onnx_path)

    eng = create_inference_engine("onnxruntime", onnx_path)
    assert eng.is_loaded
    out = eng.process_frame(np.zeros((32, 32, 3), dtype=np.uint8))
    assert out.shape == (128, 128, 3)


# ==--------------------------------------------------------------------==
# 2. Runtime version guard + honest detection
# ==--------------------------------------------------------------------==

def test_wheel_tag_matches_current_and_rejects_foreign():
    from src.runtimes.manager import _wheel_tag_matches

    cur = "cp%d%d" % (sys.version_info.major, sys.version_info.minor)
    assert _wheel_tag_matches("%s-%s-win_amd64" % (cur, cur)) is True
    # Different minor -> incompatible.
    assert _wheel_tag_matches("cp999-cp999-win_amd64") is False
    # abi3 is forward-compatible.
    assert _wheel_tag_matches("cp39-abi3-win_amd64") is True
    # Pure-python wheels carry no cp tag -> always accepted.
    assert _wheel_tag_matches("py3-none-any") is True


def test_wheel_matches_cp_rejects_free_threaded():
    from src.runtimes.manager import _wheel_matches_cp

    cur = "cp%d%d" % (sys.version_info.major, sys.version_info.minor)
    assert _wheel_matches_cp(f"onnxruntime-1.28.0-{cur}-{cur}-win_amd64.whl") is True
    # Free-threaded (cp314t) must NOT match cp314-cp314.
    assert _wheel_matches_cp(f"onnxruntime-1.28.0-{cur}-{cur}t-win_amd64.whl") is False
    # Another interpreter version must not match.
    assert _wheel_matches_cp("onnxruntime-1.28.0-cp999-cp999-win_amd64.whl") is False


def test_wheel_matches_platform_current():
    from src.runtimes.manager import _wheel_matches_platform

    assert _wheel_matches_platform("x-1.0-cp311-cp311-win_amd64.whl") is (sys.platform == "win32")
    assert _wheel_matches_platform("x-1.0-cp311-cp311-manylinux_2_27_x86_64.whl") is (sys.platform not in ("win32", "darwin"))
    assert _wheel_matches_platform("x-1.0-cp311-cp311-macosx_14_0_arm64.whl") is (sys.platform == "darwin")


def test_onnx_wheel_info_picks_matching_wheel(monkeypatch):
    import src.runtimes.manager as rm

    cur = rm._cp_tag()
    good = f"onnxruntime-1.28.0-{cur}-{cur}-win_amd64.whl"

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"urls": [
                {"filename": "onnxruntime-1.28.0-cp999-cp999-win_amd64.whl",
                 "url": "https://x/bad", "digests": {"sha256": "a" * 64}},
                {"filename": f"onnxruntime-1.28.0-{cur}-{cur}t-win_amd64.whl",
                 "url": "https://x/freet", "digests": {"sha256": "b" * 64}},
                {"filename": good,
                 "url": "https://x/good", "digests": {"sha256": "c" * 64}},
            ]}

    class _FakeRequests:
        RequestException = RuntimeError

        @staticmethod
        def get(*a, **k):
            return _Resp()

    monkeypatch.setitem(sys.modules, "requests", _FakeRequests)
    url, sha, fn = rm._onnx_wheel_info("cpu")
    assert url == "https://x/good" and fn == good and sha == "c" * 64


def test_download_resumable_rejects_bad_sha256(monkeypatch, tmp_path):
    import src.runtimes.manager as rm

    payload = b"0123456789" * 100

    class _Stream:
        def __init__(self):
            self._it = iter([payload[:512], payload[512:]])

        def iter_content(self, _n):
            for chunk in self._it:
                yield chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Resp(_Stream):
        status_code = 200
        headers = {"Content-Length": str(len(payload))}

    class _FakeRequests:
        RequestException = RuntimeError

        @staticmethod
        def get(*a, **k):
            return _Resp()

    monkeypatch.setitem(sys.modules, "requests", _FakeRequests)
    dest = str(tmp_path / "bad.whl")
    try:
        rm._download_resumable("https://x/w.whl", dest, sha256_hex="f" * 64)
        raised = False
    except RuntimeError as exc:
        raised = "SHA-256" in str(exc)
    assert raised, "must reject a download whose SHA-256 does not match"
    assert not os.path.exists(dest) and not os.path.exists(dest + ".part")


def test_store_incompatible_when_wheel_is_for_other_python(tmp_path, monkeypatch):
    import src.runtimes.manager as rm

    store = str(tmp_path)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    di = os.path.join(store, "onnxruntime-1.0.dist-info")
    os.makedirs(di, exist_ok=True)
    with open(os.path.join(di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _foreign_cp_tag())
    # cp314 wheel must NOT be injected on a 3.11 interpreter.
    assert rm.store_is_compatible_with_python() is False


def test_store_compatible_with_matching_wheel(tmp_path, monkeypatch):
    import src.runtimes.manager as rm

    store = str(tmp_path)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    di = os.path.join(store, "onnxruntime-1.0.dist-info")
    os.makedirs(di, exist_ok=True)
    with open(os.path.join(di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _current_cp_tag())
    assert rm.store_is_compatible_with_python() is True


def test_inject_runtime_paths_purges_foreign_store_then_injects(tmp_path, monkeypatch):
    """A store built for another Python (cp999) is purged at boot and then
    injected, instead of staying 'incompatible forever'."""
    import src.runtimes.manager as rm

    store = str(tmp_path)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    pkg = os.path.join(store, "torch")
    os.makedirs(pkg)
    with open(os.path.join(pkg, "__init__.py"), "w") as f:
        f.write("__version__ = '1.0.0-fake'\n")
    di = os.path.join(store, "torch-1.0.0-fake.dist-info")
    os.makedirs(di)
    with open(os.path.join(di, "WHEEL"), "w") as f:
        f.write("Tag: cp999-cp999-win_amd64\n")
    with open(os.path.join(di, "top_level.txt"), "w") as f:
        f.write("torch\n")

    pre = list(sys.path)
    try:
        rm.inject_runtime_paths()
        # The foreign leftovers must be gone...
        assert not os.path.exists(di)
        assert not os.path.exists(pkg)
        # ...and the store must now be compatible and injected.
        assert rm.store_is_compatible_with_python() is True
        assert store in sys.path
    finally:
        sys.path[:] = pre


def test_purge_removes_only_foreign_version_wheels(tmp_path, monkeypatch):
    """_purge_foreign_version_wheels removes wheels built for another CPython
    but keeps pure-python and current-version wheels."""
    import src.runtimes.manager as rm

    store = str(tmp_path)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)

    # 1) Foreign wheel (cp314 on a 3.11 interpreter) -> must be purged.
    numpy_dir = os.path.join(store, "numpy")
    os.makedirs(numpy_dir)
    with open(os.path.join(numpy_dir, "__init__.py"), "w") as f:
        f.write("__version__ = '2.5.1'\n")
    numpy_di = os.path.join(store, "numpy-2.5.1.dist-info")
    os.makedirs(numpy_di)
    with open(os.path.join(numpy_di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _foreign_cp_tag())
    with open(os.path.join(numpy_di, "top_level.txt"), "w") as f:
        f.write("numpy\n")
    # numpy.libs sibling must also go.
    os.makedirs(os.path.join(store, "numpy.libs"))

    # 2) Current-version wheel -> kept.
    cur_di = os.path.join(store, "onnxruntime-1.28.0.dist-info")
    os.makedirs(cur_di)
    with open(os.path.join(cur_di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _current_cp_tag())

    # 3) Pure-python wheel -> kept.
    py_di = os.path.join(store, "flatbuffers-25.12.19.dist-info")
    os.makedirs(py_di)
    with open(os.path.join(py_di, "WHEEL"), "w") as f:
        f.write("Tag: py3-none-any\n")

    purged = rm._purge_foreign_version_wheels()
    assert purged == 1
    assert not os.path.exists(numpy_di)
    assert not os.path.exists(numpy_dir)
    assert not os.path.exists(os.path.join(store, "numpy.libs"))
    assert os.path.isdir(cur_di)
    assert os.path.isdir(py_di)
    assert rm.store_is_compatible_with_python() is True


def test_purge_keeps_shared_package_dir_when_compatible_sibling_exists(
    tmp_path, monkeypatch
):
    """A foreign dist-info (cp314) whose package dir is ALSO used by a
    compatible dist-info (cp311, e.g. numpy) must lose only the dist-info,
    not the shared ``numpy/`` dir."""
    import src.runtimes.manager as rm

    store = str(tmp_path)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)

    numpy_dir = os.path.join(store, "numpy")
    os.makedirs(numpy_dir)
    with open(os.path.join(numpy_dir, "__init__.py"), "w") as f:
        f.write("__version__ = '2.4.6'\n")
    # Compatible sibling (what pip just installed).
    ok_di = os.path.join(store, "numpy-2.4.6.dist-info")
    os.makedirs(ok_di)
    with open(os.path.join(ok_di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _current_cp_tag())
    with open(os.path.join(ok_di, "top_level.txt"), "w") as f:
        f.write("numpy\n")
    # Foreign orphan (what pip left behind).
    foreign_di = os.path.join(store, "numpy-2.5.1.dist-info")
    os.makedirs(foreign_di)
    with open(os.path.join(foreign_di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _foreign_cp_tag())

    purged = rm._purge_foreign_version_wheels()
    assert purged == 1
    assert not os.path.exists(foreign_di)
    assert os.path.isdir(ok_di)
    assert os.path.isdir(numpy_dir)
    assert rm.store_is_compatible_with_python() is True


def _target_from_pip_command(current, cmd):
    """Destino real de un comando pip (``--target``), o el store si no lleva.

    Los instaladores instalan en un directorio de staging y solo después
    hacen el swap al store; un doble de pip que escriba siempre en el store
    dejaría el staging vacío y la validación previa al swap (a propósito)
    fallaría.
    """
    if "--target" in cmd:
        return cmd[cmd.index("--target") + 1]
    return current


def test_install_cleans_foreign_leftovers_and_detects_runtime(tmp_path, monkeypatch, isolated_runtime):
    """Regression: pip --target can orphan a dist-info from a previous Python
    (cp314 numpy next to freshly installed cp311 onnxruntime). After
    install_onnxruntime, the orphan must be gone and the runtime detected."""
    import types
    import src.runtimes.manager as rm

    # Store anidado: el staging y el ``.previous`` del instalador son
    # directorios HERMANOS del store, así que con el store en tmp_path el
    # staging caería en el directorio compartido del run de pytest y podría
    # chocar con otro test.
    store = str(tmp_path / "runtimes" / "ai_modules")
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    os.makedirs(store, exist_ok=True)

    # Orphaned foreign wheel (what pip leaves behind after reinstall).
    numpy_di = os.path.join(store, "numpy-2.5.1.dist-info")
    os.makedirs(numpy_di)
    with open(os.path.join(numpy_di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _foreign_cp_tag())
    with open(os.path.join(numpy_di, "top_level.txt"), "w") as f:
        f.write("numpy\n")

    # Fake pip: writes a real cp311 onnxruntime package + dist-info.
    def _fake_install(cmd, *a, **k):
        target = _target_from_pip_command(store, cmd)
        pkg = os.path.join(target, "onnxruntime")
        os.makedirs(pkg, exist_ok=True)
        with open(os.path.join(pkg, "__init__.py"), "w") as f:
            f.write(
                "def get_available_providers():\n"
                "    return ['CPUExecutionProvider']\n"
            )
        di = os.path.join(target, "onnxruntime-1.28.0.dist-info")
        os.makedirs(di, exist_ok=True)
        with open(os.path.join(di, "WHEEL"), "w") as f:
            f.write("Tag: %s\n" % _current_cp_tag())
        with open(os.path.join(di, "METADATA"), "w") as f:
            f.write(
                "Metadata-Version: 2.1\nName: onnxruntime\nVersion: 1.28.0\n"
            )

    class _Proc:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        @property
        def stdout(self):
            return iter([])

        def wait(self):
            return 0

    real = rm.subprocess
    monkeypatch.setattr(
        rm,
        "subprocess",
        types.SimpleNamespace(
            Popen=lambda cmd, *a, **k: (_fake_install(cmd), _Proc())[1],
            run=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
            PIPE=real.PIPE,
            STDOUT=real.STDOUT,
        ),
    )

    # La validación previa al swap se dobla: usa un subproceso, y este test
    # dobla ``subprocess`` por completo para simular pip. Lo que fija el test
    # es la purga de metadatos de otra versión de Python y la detección
    # posterior, no la sonda (que tiene sus propios tests).
    monkeypatch.setattr(
        rm, "_validate_package_in_dir",
        lambda name, target, timeout=180.0: (True, ""),
    )
    # La sonda del store también es un subproceso, y aquí ``subprocess`` está
    # doblado por completo para simular pip (su ``run`` devuelve stdout vacío,
    # sin el marcador DRAGGY-IMPORT-OK). Con el runtime PESADO, el veredicto
    # post-instalación sale de esta sonda —el proceso de la GUI ya no importa
    # onnxruntime/torch—, así que se dobla igual que ``_validate_package_in_dir``.
    rm._invalidate_store_probe_cache("onnxruntime")
    monkeypatch.setattr(
        rm,
        "_validate_store_import_subprocess",
        lambda name, timeout=180.0: (True, ""),
    )

    # Instalador ORIGINAL: este test ejercita el instalador con pip doblado y
    # el fixture de aislamiento lo neutraliza a propósito.
    import conftest as _conftest

    _conftest._ORIGINALS["install_onnxruntime"](
        "cpu", progress_callback=lambda v, m: None
    )

    assert not os.path.exists(numpy_di)
    assert rm.store_is_compatible_with_python() is True
    st = rm.onnx_status()
    assert st["installed"] is True
    assert st["version"] == "1.28.0"


def test_reinstall_worker_accepts_two_arg_progress_callback(monkeypatch):
    """Regression: the installers call ``progress_callback(percent, message)``
    with TWO args; the dialog's worker used ``lambda v:`` (one arg) -> every
    Install/Retry in the app crashed with TypeError instead of installing."""
    import src.ui.dependencies_dialog as dd

    calls = []

    def _fake_reinstall(dep_id, progress_callback=None, parent=None,
                        abort_event=None, timeout=None):
        progress_callback(33, "Installing ONNX Runtime...")
        progress_callback(100, "ONNX Runtime installed")

    monkeypatch.setattr(dd.dependencies, "reinstall", _fake_reinstall)

    worker = dd._ReinstallWorker("onnxruntime")
    ok, failed = [], []
    worker.finished_ok.connect(ok.append)
    worker.failed.connect(lambda did, msg: failed.append(msg))
    worker.run()
    assert ok == ["onnxruntime"]
    assert failed == []
    worker.deleteLater()


def test_update_chain_worker_accepts_two_arg_progress_callback(monkeypatch):
    """Same contract bug in update_chain.py: _DependencyUpdateWorker._progress
    must accept (percent, message), not just percent."""
    import src.ui.update_chain as uc

    def _fake_install(progress_callback=None, parent=None, abort_event=None):
        progress_callback(50, "Installing PyTorch...")

    worker = uc._DependencyUpdateWorker("torch", _fake_install)
    ok, failed = [], []
    worker.finished_ok.connect(lambda: ok.append(True))
    worker.failed.connect(failed.append)
    worker.run()
    assert ok == [True]
    assert failed == []
    worker.deleteLater()


def test_can_import_rejects_empty_namespace_package(monkeypatch, tmp_path):
    """An empty ``pkg/`` dir on sys.path imports as a namespace package with
    spec.origin == None. We must NOT treat that as 'installed'."""
    from src.runtimes.manager import _can_import

    pkg = tmp_path / "empty_ns_pkg"
    pkg.mkdir()  # no __init__.py -> namespace package
    monkeypatch.syspath_prepend(str(tmp_path))
    assert _can_import("empty_ns_pkg") is False


def test_installers_are_separated_in_registry():
    """torch and onnxruntime must have independent reinstall fns."""
    import src.dependencies as dependencies
    import src.runtimes.manager as rm

    fns = {e["id"]: e.get("reinstall_fn") for e in dependencies.REGISTRY}
    assert fns["torch"] is rm.install_pytorch
    assert fns["onnxruntime"] is rm.install_onnxruntime
    assert fns["torch"] is not fns["onnxruntime"]


def test_pip_install_commands_are_private_and_do_not_use_user_cache():
    """Los instaladores deben invocar el pip privado y bloquear la
    configuración/caché del Python del usuario."""
    import src.runtimes.manager as rm

    torch_cmd = rm._build_pytorch_command("cpu")
    onnx_cmd = rm._build_onnx_command("cpu")
    for cmd in (torch_cmd, onnx_cmd):
        assert cmd[0] == sys.executable
        assert cmd[1:4] == ["-I", "-m", "pip"]
        assert "--isolated" in cmd
        assert "--no-cache-dir" in cmd
        assert "--ignore-installed" in cmd
        assert "--only-binary=:all:" in cmd
        assert "--target" in cmd
        assert rm.get_runtime_modules_dir() in cmd

    old = {
        key: os.environ.get(key)
        for key in ("PYTHONPATH", "VIRTUAL_ENV", "PIP_CONFIG_FILE", "PIP_INDEX_URL")
    }
    os.environ.update({
        "PYTHONPATH": "C:/foreign/site-packages",
        "VIRTUAL_ENV": "C:/foreign/venv",
        "PIP_CONFIG_FILE": "C:/foreign/pip.ini",
        "PIP_INDEX_URL": "https://foreign.example/simple",
    })
    try:
        env = rm._isolated_pip_env()
        assert "PYTHONPATH" not in env
        assert "VIRTUAL_ENV" not in env
        assert "PIP_CONFIG_FILE" not in env
        assert "PIP_INDEX_URL" not in env
        assert env["PYTHONNOUSERSITE"] == "1"
        assert env["PIP_NO_CACHE_DIR"] == "1"
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_runtime_version_is_read_only_from_private_store(tmp_path, monkeypatch):
    """El estado no debe enseñar la versión de torch/onnx del sistema."""
    import src.runtimes.manager as rm

    store = str(tmp_path)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    dist = os.path.join(store, "torch-9.9.9.dist-info")
    os.makedirs(dist)
    with open(os.path.join(dist, "METADATA"), "w", encoding="utf-8") as fh:
        # Salto de línea REAL (\n): importlib.metadata parsea el METADATA
        # como mensaje email; con '\\n' literal toda la línea sería un solo
        # header "Metadata-Version" y Name/Version no existirían.
        fh.write("Metadata-Version: 2.1\nName: torch\nVersion: 9.9.9\n")
    assert rm._version_of("torch") == "9.9.9"


def test_pytorch_install_command_includes_onnx_package():
    """torch.onnx.export (torch 2.6+) needs the 'onnx' package; the
    PyTorch installer must install it alongside torch."""
    from src.runtimes.manager import _build_pytorch_command

    plan = {
        "variant": "cpu",
        "versions": {"torch": "2.14.0", "torchvision": "0.29.0", "torchaudio": "2.11.0"},
        "source": "index",
        "note": "",
        "attempts": [],
    }
    cmd = _build_pytorch_command("cpu", plan)
    # Las versiones salen del plan resuelto contra los índices reales (antes
    # era un pin estático que podía no existir en el índice elegido).
    assert "torch==2.14.0" in cmd
    assert "onnx" in cmd
    # Se instala con --target (store local) y desde el índice de PyTorch.
    assert "--target" in cmd
    assert any("download.pytorch.org" in part for part in cmd)
    # onnx/onnxscript solo viven en PyPI, así que el comando debe combinar el
    # índice de PyTorch con PyPI como índice adicional (regresión: "No matching
    # distribution found for onnx").
    assert "https://pypi.org/simple" in cmd


def test_hf_engine_detection_ignores_system_runtime(monkeypatch):
    """La detección de motores de IA usa el store privado, aunque exista
    torch/onnxruntime en el Python que ejecuta los tests."""
    import src.ai.hf_search as hf
    import src.runtimes.manager as rm

    monkeypatch.setattr(rm, "torch_status", lambda: {"installed": False, "gpu": False, "version": "—"})
    monkeypatch.setattr(rm, "onnx_status", lambda: {"installed": False, "gpu": False, "version": "—"})
    assert hf._check_torch()["installed"] is False
    assert hf._check_onnxruntime()["installed"] is False


def test_runtime_pip_failure_surfaces_pip_output(monkeypatch):
    """_run_pip must include the tail of pip's output in the exception."""
    import types
    import src.runtimes.manager as rm

    class _Proc:
        def __init__(self):
            self.stdout = iter([
                "Collecting bogus\n",
                "  ERROR: Could not find a version that satisfies the requirement\n",
                "No matching distribution found for bogus\n",
            ])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def wait(self):
            return 1

    def _fake_popen(cmd, *a, **k):
        return _Proc()

    def _fake_run(*a, **k):
        return types.SimpleNamespace(returncode=0, stdout="pip 23.0\n", stderr="")

    real = rm.subprocess
    monkeypatch.setattr(rm, "subprocess", types.SimpleNamespace(
        Popen=_fake_popen, run=_fake_run, PIPE=real.PIPE, STDOUT=real.STDOUT
    ))

    raised = False
    msg = ""
    try:
        rm._run_pip(["pip", "install", "bogus"], lambda p, m: None, 0, 100, "install")
    except RuntimeError as exc:
        raised = True
        msg = str(exc)
    assert raised
    assert "No matching distribution" in msg
    assert "pip exited with code 1" in msg


def test_download_fraction_parses_pip_progress_lines():
    from src.runtimes.manager import _download_fraction

    assert _download_fraction("  2.4/2.4 GB ? 0:01:26") == 1.0
    assert _download_fraction("  1.2/2.4 GB ? 0:00:43") == 0.5
    assert _download_fraction("  6.1/6.1 MB 73.4 MB/s 0:00:00") == 1.0
    assert _download_fraction("Collecting torch") is None
    assert _download_fraction("") is None


def test_friendly_phase_maps_pip_lines():
    from src.runtimes.manager import _friendly_phase

    assert _friendly_phase("Collecting torch") == "Preparando la descarga..."
    assert _friendly_phase("Downloading torch-2.5.1.whl") == "Descargando..."
    assert _friendly_phase("Installing collected packages: numpy, torch") == "Instalando..."
    assert _friendly_phase("Successfully installed numpy-2.4.6") == "Completando..."
    assert _friendly_phase("") == ""


def test_run_pip_hides_internals_and_tracks_download(monkeypatch):
    """Regression (UX): the progress UI must receive ONLY friendly Spanish
    phases and honest, monotonic percentages — never raw pip output lines."""
    import types
    import src.runtimes.manager as rm

    class _Proc:
        def __init__(self):
            self._lines = iter([
                "Looking in indexes: https://download.pytorch.org/whl/cpu\n",
                "Collecting torch\n",
                "Downloading torch-2.5.1%2Bcpu-cp311-cp311-win_amd64.whl (100.0 MB)\n",
                "  50.0/100.0 MB ? 0:00:30\n",
                "  100.0/100.0 MB ? 0:00:59\n",
                "Installing collected packages: numpy, torch\n",
                "Successfully installed numpy-2.4.6 torch-2.5.1\n",
            ])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        @property
        def stdout(self):
            return self._lines

        def wait(self):
            return 0

    real = rm.subprocess
    monkeypatch.setattr(rm, "subprocess", types.SimpleNamespace(
        Popen=lambda *a, **k: _Proc(),
        run=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="pip 26\n", stderr=""),
        PIPE=real.PIPE,
        STDOUT=real.STDOUT,
    ))

    calls = []
    rm._run_pip(
        ["pip", "install", "torch"],
        lambda p, m: calls.append((p, m)),
        5, 99, "Descargando PyTorch...",
    )

    assert calls, "progress callback must fire"
    # Nothing raw from pip may leak into the UI.
    raw = " ".join(m for _, m in calls).lower()
    for leaked in ("collecting torch", "successfully installed", "looking in indexes",
                   "pip exited", "wheel", "download.pytorch.org"):
        assert leaked not in raw, f"pip internals leaked into UI: {leaked!r}"
    # Percentages stay within the promised window and never go backwards.
    pcts = [p for p, _ in calls]
    assert pcts == sorted(pcts)
    assert all(5 <= p <= 99 for p in pcts)
    assert pcts[-1] == 99
    # The download fraction must drive the bar (100 MB -> 99%).
    assert any(p >= 95 for p in pcts)


def test_run_pip_cancels_when_abort_event_set(monkeypatch):
    """A set abort_event must kill the pip process and raise
    'cancelled by user' instead of hanging forever."""
    import threading
    import types
    import src.runtimes.manager as rm

    class _Proc:
        def __init__(self):
            self._lines = iter(["Collecting torch\n"])
            self._terminated = False

        @property
        def stdout(self):
            return self._lines

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0 if self._terminated else None

        def terminate(self):
            self._terminated = True

        def kill(self):
            self._terminated = True

    real = rm.subprocess
    monkeypatch.setattr(rm, "subprocess", types.SimpleNamespace(
        Popen=lambda *a, **k: _Proc(),
        run=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="pip\n", stderr=""),
        PIPE=real.PIPE,
        STDOUT=real.STDOUT,
    ))

    abort = threading.Event()
    abort.set()
    with pytest.raises(RuntimeError, match="cancelled by user"):
        rm._run_pip(
            ["pip", "install", "torch"], None, 0, 100, "install",
            abort_event=abort,
        )


def test_run_pip_times_out_with_wall_clock(monkeypatch):
    """A wall-clock timeout must stop pip and raise a clear error instead
    of letting 'Install' spin forever on a stalled network."""
    import types
    import src.runtimes.manager as rm

    class _Proc:
        def __init__(self):
            self._lines = iter(["Collecting torch\n"])
            self._terminated = False

        @property
        def stdout(self):
            return self._lines

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0 if self._terminated else None

        def terminate(self):
            self._terminated = True

        def kill(self):
            self._terminated = True

    real = rm.subprocess
    monkeypatch.setattr(rm, "subprocess", types.SimpleNamespace(
        Popen=lambda *a, **k: _Proc(),
        run=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="pip\n", stderr=""),
        PIPE=real.PIPE,
        STDOUT=real.STDOUT,
    ))

    with pytest.raises(RuntimeError, match="timed out"):
        # timeout=0 → el deadline ya está vencido al entrar en el bucle.
        rm._run_pip(
            ["pip", "install", "torch"], None, 0, 100, "install",
            timeout=0,
        )


def test_connectivity_probe_classifies_network_failures(monkeypatch):
    """The pre-install probe must categorize firewall/DNS/SSL/proxy failures
    and mark them fatal, while timeouts and partial failures stay non-fatal."""
    import json
    import types
    import src.runtimes.manager as rm

    rm.clear_connectivity_cache()

    def _fake_run(stdout: str):
        def run(*a, **k):
            return types.SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        return run

    cases = {
        "all-ok": ({"download.pytorch.org": {"status": "ok", "code": 200},
                     "PyPI": {"status": "ok", "code": 200}, "__proxy__": ""}, False),
        "dns": ({"download.pytorch.org": {"status": "dns"},
                 "PyPI": {"status": "dns"}, "__proxy__": ""}, True),
        "refused": ({"download.pytorch.org": {"status": "refused"},
                     "PyPI": {"status": "refused"}, "__proxy__": ""}, True),
        "ssl": ({"download.pytorch.org": {"status": "ssl",
                                           "detail": "CERTIFICATE_VERIFY_FAILED"},
                 "PyPI": {"status": "ssl"}, "__proxy__": ""}, True),
        "proxy": ({"download.pytorch.org": {"status": "proxy", "code": 407},
                   "PyPI": {"status": "proxy", "code": 407},
                   "__proxy__": "http://p:8080"}, True),
        "timeout": ({"download.pytorch.org": {"status": "timeout"},
                     "PyPI": {"status": "ok", "code": 200}, "__proxy__": ""}, False),
    }

    for name, (payload, expect_fatal) in cases.items():
        monkeypatch.setattr(rm.subprocess, "run", _fake_run(json.dumps(payload)))
        report = rm.run_connectivity_probe(timeout=1, use_cache=False)
        assert report["fatal"] is expect_fatal, (name, report)
        assert report["summary"], name

    # Definitive block must fail fast with a specific hint.
    rm.clear_connectivity_cache()
    monkeypatch.setattr(rm.subprocess, "run",
                        _fake_run(json.dumps(cases["refused"][0])))
    with pytest.raises(RuntimeError, match="firewall"):
        rm._preflight_connectivity()

    # All reachable → no exception.
    rm.clear_connectivity_cache()
    monkeypatch.setattr(rm.subprocess, "run",
                        _fake_run(json.dumps(cases["all-ok"][0])))
    assert rm._preflight_connectivity()["ok"] is True


def test_connectivity_probe_cache_skips_reprobe(monkeypatch):
    """A non-fatal probe result is cached for a few minutes so consecutive
    runtime installs don't re-test the network; fatal results are NOT cached
    (a fixed network must not stay blocked by a stale cache)."""
    import json
    import types
    import src.runtimes.manager as rm

    def _resp(status):
        code = 200 if status == "ok" else None
        payload = {
            "download.pytorch.org": {"status": status, "code": code},
            "PyPI": {"status": status, "code": code},
            "__proxy__": "",
        }
        return types.SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr="")

    rm.clear_connectivity_cache()
    calls = {"n": 0}

    def _counting(status):
        def run(*a, **k):
            calls["n"] += 1
            return _resp(status)
        return run

    monkeypatch.setattr(rm.subprocess, "run", _counting("ok"))
    first = rm.run_connectivity_probe(timeout=1)
    second = rm.run_connectivity_probe(timeout=1)
    assert first["ok"] and second["ok"]
    assert calls["n"] == 1, calls  # second call served from cache

    # Fatal results must NOT be cached.
    rm.clear_connectivity_cache()
    monkeypatch.setattr(rm.subprocess, "run", lambda *a, **k: _resp("refused"))
    assert rm.run_connectivity_probe(timeout=1)["fatal"] is True

    calls["n"] = 0
    monkeypatch.setattr(rm.subprocess, "run", _counting("ok"))
    assert rm.run_connectivity_probe(timeout=1)["ok"] is True
    assert calls["n"] == 1, calls  # fatal was not cached → subprocess ran again

    # clear_connectivity_cache invalidates an otherwise-fresh entry.
    rm.clear_connectivity_cache()
    calls["n"] = 0
    rm.run_connectivity_probe(timeout=1)
    assert calls["n"] == 1


def test_install_pytorch_fails_fast_on_blocked_network(monkeypatch):
    """A fatal connectivity probe must abort install_pytorch BEFORE pip runs,
    so the user gets the firewall/SSL diagnosis instead of a long hang."""
    import src.runtimes.manager as rm

    monkeypatch.setattr(rm, "_is_python_version_supported", lambda: True)

    def _fail(*a, **k):
        raise RuntimeError("No se pudo contactar con los servidores (firewall/SSL)")
    monkeypatch.setattr(rm, "_preflight_connectivity", _fail)

    pip_called = {"v": False}
    monkeypatch.setattr(rm, "_run_pip", lambda *a, **k: pip_called.__setitem__("v", True))

    with pytest.raises(RuntimeError, match="firewall/SSL"):
        rm.install_pytorch(variant="cpu", progress_callback=None)
    assert pip_called["v"] is False


def test_classify_pip_failure_categories():
    """pip's raw output must map to the real cause (disk/SSL/proxy/network/version)
    so the install dialog can stop blaming the internet for everything."""
    from src.runtimes.manager import _classify_pip_failure

    assert _classify_pip_failure(
        "OSError: [Errno 28] No space left on device") == "disk_space"
    assert _classify_pip_failure(
        "ERROR: Could not install packages due to an OSError: [Errno 28] "
        "No space left on device") == "disk_space"
    assert _classify_pip_failure(
        "SSLError: certificate verify failed: unable to get local issuer "
        "certificate") == "ssl"
    assert _classify_pip_failure(
        "Could not fetch URL ... TLS/SSL connection has been closed") == "ssl"
    assert _classify_pip_failure(
        "Retrying after connection broken by 'ProxyError('Cannot connect to "
        "proxy.')'") == "proxy"
    assert _classify_pip_failure("407 Proxy Authentication Required") == "proxy"
    assert _classify_pip_failure("Connection refused") == "network"
    assert _classify_pip_failure("ReadTimeoutError: timed out") == "network"
    assert _classify_pip_failure(
        "Could not find a version that satisfies the requirement torch "
        "(from versions: none)") == "no_version"
    assert _classify_pip_failure("No matching distribution found for torch") == "no_version"
    assert _classify_pip_failure("Some totally unexpected failure") == "pip"


def test_run_pip_checked_appends_probe_summary(monkeypatch):
    """When the network probe passed but pip still fails, the error must say
    so (pip problem), not blame the internet; cancellations stay untouched."""
    import src.runtimes.manager as rm

    def _pip_fail(*a, **k):
        raise RuntimeError("pip falló: X")
    monkeypatch.setattr(rm, "_run_pip", _pip_fail)

    report = {"summary": "Red verificada: los servidores de descarga son accesibles."}
    with pytest.raises(RuntimeError) as exc:
        rm._run_pip_checked(report, ["pip"], None, 0, 100, "install")
    assert "pip falló: X" in str(exc.value)
    assert "Red verificada" in str(exc.value)

    def _pip_cancel(*a, **k):
        raise RuntimeError("cancelled by user")
    monkeypatch.setattr(rm, "_run_pip", _pip_cancel)
    with pytest.raises(RuntimeError, match="cancelled by user"):
        rm._run_pip_checked(report, ["pip"], None, 0, 100, "install")


def test_required_disk_bytes_scale_with_variant():
    """CUDA wheels need far more disk than CPU; onnxruntime is the light one."""
    from src.runtimes.manager import _required_disk_bytes

    pt_cpu = _required_disk_bytes("pytorch", "cpu")
    pt_cuda = _required_disk_bytes("pytorch", "cuda126")
    onx_cpu = _required_disk_bytes("onnxruntime", "cpu")

    assert pt_cuda[0] > pt_cpu[0] and pt_cuda[1] > pt_cpu[1]
    assert onx_cpu[0] < pt_cpu[0]
    # "all" sums both packages.
    all_cpu = _required_disk_bytes("all", "cpu")
    assert all_cpu[0] == pt_cpu[0] + onx_cpu[0]
    assert all_cpu[1] == pt_cpu[1] + onx_cpu[1]


def test_check_disk_space_passes_on_healthy_disk(monkeypatch):
    """Plenty of free space must NOT abort the install."""
    import src.runtimes.manager as rm

    monkeypatch.setattr(rm, "_free_bytes", lambda p: 100 * 1024**3)
    monkeypatch.setattr(rm, "_device_id", lambda p: "same")
    rm._check_disk_space("pytorch", "cpu")
    rm._check_disk_space("all", "cuda126")


def test_check_disk_space_aborts_when_disk_full(monkeypatch):
    """A full disk must raise BEFORE pip runs, naming the variant and cause."""
    import src.runtimes.manager as rm

    monkeypatch.setattr(rm, "_free_bytes", lambda p: 1)
    monkeypatch.setattr(rm, "_device_id", lambda p: "same")
    with pytest.raises(RuntimeError) as exc:
        rm._check_disk_space("pytorch", "cuda126")
    msg = str(exc.value)
    assert "espacio" in msg.lower()
    assert "CUDA" in msg


def test_check_disk_space_unmeasurable_does_not_block(monkeypatch):
    """If disk usage can't be measured (-1), don't block; pip reports later."""
    import src.runtimes.manager as rm

    monkeypatch.setattr(rm, "_free_bytes", lambda p: -1)
    monkeypatch.setattr(rm, "_device_id", lambda p: "")
    rm._check_disk_space("pytorch", "cpu")  # no raise


def test_install_pytorch_checks_disk_before_pip(monkeypatch):
    """The disk preflight runs before pip: on a full disk pip must not start."""
    import src.runtimes.manager as rm

    monkeypatch.setattr(rm, "_is_python_version_supported", lambda: True)
    monkeypatch.setattr(rm, "_preflight_connectivity", lambda: {"summary": "ok"})
    monkeypatch.setattr(rm, "_resolve_variant", lambda v: "cuda126")
    monkeypatch.setattr(rm, "_free_bytes", lambda p: 1)
    monkeypatch.setattr(rm, "_device_id", lambda p: "same")

    pip_called = {"v": False}
    monkeypatch.setattr(rm, "_run_pip_checked",
                        lambda *a, **k: pip_called.__setitem__("v", True))

    with pytest.raises(RuntimeError, match="espacio"):
        rm.install_pytorch(variant="auto", progress_callback=None)
    assert pip_called["v"] is False


def test_download_file_aborts_and_removes_partial(tmp_path, monkeypatch):
    """Single-stream download must honor abort_event and clean up the
    partial file instead of leaving a corrupt archive behind."""
    import threading
    import src.ffmpeg.downloader as dl

    dest = tmp_path / "partial.zip"

    class _Resp:
        def __init__(self):
            self._chunks = iter([b"x" * 16])

        def raise_for_status(self):
            return None

        @property
        def headers(self):
            return {"content-length": "32"}

        def iter_content(self, chunk_size=0):
            for chunk in self._chunks:
                yield chunk

    def _fake_get(url, **kwargs):
        return _Resp()

    monkeypatch.setattr(dl.requests, "get", _fake_get)

    abort = threading.Event()
    abort.set()
    with pytest.raises(RuntimeError, match="cancelled by user"):
        dl._download_file("https://example.com/ffmpeg.zip", str(dest), abort_event=abort)
    assert not dest.exists()


def test_deadline_check_raises_on_timeout():
    """_deadline_check must translate an expired wall-clock budget into a
    RuntimeError (cancellation is tested via the download tests)."""
    import time
    import src.ffmpeg.downloader as dl

    with pytest.raises(RuntimeError, match="timed out"):
        dl._deadline_check(None, time.monotonic() - 1)


def test_ffmpeg_download_urls_windows_has_live_mirror():
    """El mirror Windows del FFmpeg estándar apunta al build estático BtbN
    gpl (libplacebo + x264/x265 + SVT-AV1, en zip) con backup en gyan.dev.
    La URL antigua de gyan (``ffmpeg-release-full.zip``) ya no existe (404)."""
    from src.config import FFMPEG_DOWNLOAD_URLS

    info = FFMPEG_DOWNLOAD_URLS["Windows"]
    assert "ffmpeg-release-full.zip" not in info["url"]
    assert "BtbN" in info["url"] and "win64-gpl.zip" in info["url"]
    assert info["archive_type"] == "zip"
    assert "essentials" in info["backup_url"]
    assert info["backup_archive_type"] == "zip"


def test_download_ffmpeg_falls_back_to_backup_mirror(tmp_path, monkeypatch):
    """Si el mirror primario falla (404/red), download_ffmpeg prueba el
    ``backup_url`` declarado en FFMPEG_DOWNLOAD_URLS antes de rendirse."""
    import zipfile
    import src.ffmpeg.downloader as dl
    from src.config import FFMPEG_DOWNLOAD_URLS

    win = FFMPEG_DOWNLOAD_URLS["Windows"]
    bin_dir = tmp_path / "ffmpeg"
    monkeypatch.setattr(dl, "get_ffmpeg_dir", lambda: str(bin_dir))
    monkeypatch.setattr(dl, "_probe_url_metadata", lambda url: (None, False))
    hits = []

    def fake_download_file(url, archive_path, **kwargs):
        hits.append(url)
        if url == win["url"]:
            raise RuntimeError("404 Client Error: Not Found")
        with zipfile.ZipFile(archive_path, "w") as z:
            z.writestr("ffmpeg/bin/" + dl.get_ffmpeg_executable_name(), b"x")
            z.writestr("ffmpeg/bin/" + dl.get_ffprobe_executable_name(), b"x")

    monkeypatch.setattr(dl, "_download_file", fake_download_file)

    path = dl.download_ffmpeg(progress_callback=None)
    assert path == os.path.join(str(bin_dir), dl.get_ffmpeg_executable_name())
    assert os.path.exists(path)
    assert os.path.exists(os.path.join(str(bin_dir), dl.get_ffprobe_executable_name()))
    assert hits == [win["url"], win["backup_url"]]


def test_download_ffmpeg_raises_when_all_mirrors_fail(tmp_path, monkeypatch):
    """Si TODOS los mirrors fallan, download_ffmpeg lanza RuntimeError en
    lugar de dejar un binario medio instalado."""
    import src.ffmpeg.downloader as dl

    monkeypatch.setattr(dl, "get_ffmpeg_dir", lambda: str(tmp_path / "ffmpeg"))
    monkeypatch.setattr(dl, "_probe_url_metadata", lambda url: (None, False))

    def boom(url, archive_path, **kwargs):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(dl, "_download_file", boom)

    with pytest.raises(RuntimeError, match="All FFmpeg download sources failed"):
        dl.download_ffmpeg(progress_callback=None)


# ==--------------------------------------------------------------------==
# 3. KIND_MODEL rows stay out of the Binaries tab (UI)
# ==--------------------------------------------------------------------==

def test_dependencies_dialog_excludes_model_rows_from_binaries_tab(qapp):
    from src import dependencies as depmod
    from src.ui.dependencies_dialog import DependenciesDialog

    dialog = DependenciesDialog()
    try:
        dialog._populate()
        kinds = [r.info.get("kind") for r in dialog._row_widgets]
        # The Binaries tab must never render a model slot.
        assert depmod.KIND_MODEL not in kinds
        assert depmod.KIND_BINARY in kinds
        assert depmod.KIND_RUNTIME in kinds
        assert len(dialog._row_widgets) == 3
    finally:
        dialog.close()


def test_list_all_still_exposes_model_slots():
    """The KIND_MODEL filter is UI-only; list_all() still sees the 4 slots."""
    from src import dependencies as depmod
    kinds = [i["kind"] for i in depmod.list_all()]
    assert kinds.count(depmod.KIND_MODEL) == 4


# ==--------------------------------------------------------------------==
# 4. UI responsiveness (resize + tab switch, no crash)
# ==--------------------------------------------------------------------==

def test_dependencies_dialog_responsive(qapp):
    from src.ui.dependencies_dialog import DependenciesDialog

    dialog = DependenciesDialog()
    dialog._check_timer.stop()  # avoid background upstream check during test
    dialog.show()
    try:
        # Large size is honoured exactly.
        dialog.resize(1200, 800)
        qapp.processEvents()
        assert dialog.width() == 1200 and dialog.height() == 800

        # A size below the 720x460 minimum is clamped, not ignored.
        dialog.resize(600, 400)
        qapp.processEvents()
        assert dialog.width() >= 720 and dialog.height() >= 460

        # El diálogo default es SOLO Dependencies (binarios): no tiene
        # pestañas y no construye el catálogo de motores.
        assert dialog.engines_tab is None

        # Modo AI Engines: solo el catálogo, sin filas de binarios, y
        # respeta el resize igual que el modo binarios.
        engines_dialog = DependenciesDialog(initial_tab="ai_engines")
        engines_dialog._check_timer.stop()
        engines_dialog.show()
        try:
            assert engines_dialog.engines_tab is not None
            engines_dialog.resize(1200, 800)
            qapp.processEvents()
            assert engines_dialog.width() == 1200 and engines_dialog.height() == 800
            engines_dialog.resize(600, 400)
            qapp.processEvents()
            assert engines_dialog.width() >= 720 and engines_dialog.height() >= 460
        finally:
            engines_dialog.close()
    finally:
        dialog.close()


def test_dependencies_dialog_fits_the_screen(qapp):
    """El diálogo no puede abrirse más grande que el área útil de la pantalla.

    Con escalado de Windows (150 % en un panel de 1366x768) el área LÓGICA se
    queda en ~911x512: un 960x640 fijo se salía y los botones quedaban fuera.
    El contenido ya se desplaza por dentro, así que basta con respetar el área.
    """
    from PySide6.QtWidgets import QApplication, QScrollArea
    from src.ui.dependencies_dialog import DependenciesDialog

    for mode in (None, "ai_engines"):
        dialog = DependenciesDialog(initial_tab=mode)
        dialog._check_timer.stop()
        try:
            dialog.show()
            QApplication.processEvents()
            available = (dialog.screen()
                         or QApplication.primaryScreen()).availableGeometry()
            assert dialog.width() <= available.width(), (dialog.width(), available.width())
            assert dialog.height() <= available.height(), (dialog.height(), available.height())
            # El contenido se desplaza en su propio scroll (nunca se recorta).
            assert dialog.findChildren(QScrollArea)
        finally:
            dialog.close()


def test_preferences_dialog_diagnostics_tab(qapp, monkeypatch):
    """La pestaña Diagnostics muestra la ruta de logs y el botón abre la
    carpeta en el gestor de archivos (QDesktopServices.openUrl)."""
    from src.ui import preferences_dialog as pd

    opened = []
    monkeypatch.setattr(
        pd.QDesktopServices, "openUrl", lambda url: opened.append(url.toString())
    )

    dialog = pd.PreferencesDialog()
    try:
        assert dialog.tabs.count() == 4
        assert dialog.tabs.tabText(2) == "Diagnostics"
        assert dialog.lbl_logs_dir.text()
        assert dialog.lbl_backups.text().startswith("Crash report backups")
        dialog._open_logs_folder()
        dialog._open_backups_folder()
        assert len(opened) == 2
        assert opened[0].startswith("file:")
        assert opened[1].startswith("file:") and opened[1].endswith("backup")
    finally:
        dialog.close()


def test_preferences_detail_selector_needs_gpu_post(qapp, monkeypatch):
    """El ajuste de detalle se deshabilita (y se explica) sin post-proceso GPU.

    Caso real: la lista ofrecía "Fast (0.6x, ~2x fps)" con el post-proceso en
    GPU apagado, que es el default. Elegirlo guardaba la preferencia pero no
    cambiaba ni un frame: la reducción de la entrada al modelo la hace el
    grafo envuelto (ONNX + GPU post), y en un motor PyTorch no se aplica
    nunca. La interfaz no puede ofrecer un ajuste que no va a hacer nada.
    """
    from src.ui import preferences_dialog as pd
    from src import preferences as prefs

    real_get = prefs.get

    def fake_get(key, default=None):
        if key == pd._GPU_POST_KEY:
            return False
        if key == pd._DETAIL_KEY:
            return "fast"  # el valor que antes se guardaba sin efecto alguno
        return real_get(key, default)

    monkeypatch.setattr(prefs, "get", fake_get)

    dialog = pd.PreferencesDialog()
    try:
        # Sin post-proceso en GPU: selector apagado, pero el valor guardado no
        # se pierde y la nota dice por qué.
        assert dialog.chk_gpu_post.isChecked() is False
        assert dialog.cmb_detail.isEnabled() is False
        assert dialog.cmb_detail.currentData() == "fast"
        assert dialog.lbl_detail_note.isHidden() is False
        assert "GPU post-processing" in dialog.lbl_detail_note.text()

        # Al marcarlo, el ajuste pasa a ser elegible.
        dialog.chk_gpu_post.setChecked(True)
        assert dialog.cmb_detail.isEnabled() is True

        # Y volver a desmarcarlo no debe dejar el selector mintiendo.
        dialog.chk_gpu_post.setChecked(False)
        assert dialog.cmb_detail.isEnabled() is False
        assert dialog.cmb_detail.currentData() == "fast"
    finally:
        dialog.close()


def test_preferences_dialog_about_tab(qapp):
    """La pestaña About muestra versión, arquitectura y enlaces al repo/issues."""
    from src.ui import preferences_dialog as pd
    from src.config import APP_NAME, APP_VERSION, ISSUES_URL, REPO_URL

    dialog = pd.PreferencesDialog()
    try:
        about_widget = dialog.tabs.widget(3)
        assert dialog.tabs.tabText(3) == "About"
        # Recorre las QLabel de la pestaña y verifica versión + links.
        from PySide6.QtWidgets import QLabel

        joined = "\n".join(child.text() for child in about_widget.findChildren(QLabel))
        assert APP_NAME in joined
        assert f"Version {APP_VERSION}" in joined
        assert REPO_URL in joined
        assert ISSUES_URL in joined
    finally:
        dialog.close()


def test_preferences_dialog_fits_the_screen_and_scrolls(qapp):
    """El diálogo no puede salir más alto que el área útil de la pantalla.

    Caso real: la pestaña Behavior (siete secciones con explicaciones largas)
    medía ~1236 px de contenido, así que el diálogo crecía más que la pantalla
    y los botones OK/Cancel quedaban por debajo del borde, fuera de alcance.
    """
    from PySide6.QtWidgets import QApplication, QScrollArea
    from src.ui import preferences_dialog as pd

    dialog = pd.PreferencesDialog()
    try:
        dialog.show()
        QApplication.processEvents()
        screen = dialog.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry()
        assert dialog.height() <= available.height(), (dialog.height(), available.height())
        assert dialog.width() <= available.width(), (dialog.width(), available.width())
        # Cada pestaña vive dentro de un área desplazable: lo que no quepa se
        # alcanza con la barra, no se recorta.
        for index in range(dialog.tabs.count()):
            assert isinstance(dialog.tabs.widget(index), QScrollArea)
        # Los botones quedan FUERA del scroll: se ven siempre.
        assert dialog.btn_ok.isVisible() and dialog.btn_cancel.isVisible()
        bottom = dialog.btn_ok.mapToGlobal(dialog.btn_ok.rect().bottomLeft()).y()
        assert bottom <= available.y() + available.height()
    finally:
        dialog.close()


def test_hardware_dialog_lists_codecs_per_device(qapp):
    """La ventana de hardware lista los códecs disponibles por dispositivo."""
    from PySide6.QtWidgets import QLabel
    from src.ui.hardware_dialog import HardwareDialog

    info = {
        "cpu": {"name": "Test CPU", "cores": 6, "threads": 12},
        "gpus": [{"name": "NVIDIA GeForce RTX 3060", "vendor": "NVIDIA",
                  "memory": "12288 MiB"}],
        "recommended_device": "NVIDIA GPU",
    }
    codecs = {
        "CPU": [("libx264", "H.264 (CPU)"), ("libx265", "HEVC (CPU)"),
                ("ffv1", "FFV1 (lossless)")],
        "NVIDIA GPU (NVIDIA GeForce RTX 3060)": [
            ("h264_nvenc", "H.264 NVENC (8-bit)"),
            ("hevc_nvenc", "HEVC NVENC (8-bit)"),
        ],
    }
    dlg = HardwareDialog(info, compatible_codecs=codecs)
    try:
        texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        joined = "\n".join(texts)
        # Cabecera de la sección + recuento total y por dispositivo.
        assert any("Codecs available" in t for t in texts)
        assert any("5 codec(s) across 2 device(s)" in t for t in texts)
        assert any("CPU" in t and "3 codec(s)" in t for t in texts)
        assert any("NVIDIA GPU (NVIDIA GeForce RTX 3060)" in t and "2 codec(s)" in t
                   for t in texts)
        # Cada códec, con su encoder y formato de píxel al lado.
        assert "H.264 NVENC (8-bit)" in joined
        assert "hevc_nvenc" in joined and "yuv420p" in joined
        assert "FFV1 (lossless)" in joined and "libx264" in joined
    finally:
        dlg.deleteLater()


def test_hardware_dialog_without_codecs_says_so(qapp):
    """Sin datos de códecs lo dice, en vez de mostrar una sección vacía."""
    from PySide6.QtWidgets import QLabel
    from src.ui.hardware_dialog import HardwareDialog

    dlg = HardwareDialog({"cpu": {}, "gpus": []})
    try:
        texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        assert any("Not detected yet" in t for t in texts)
    finally:
        dlg.deleteLater()


def test_hardware_dialog_redetect_button_and_refresh(qapp):
    """El botón de redetectar llama a la función del programa y el diálogo se
    refresca en el sitio, sin cerrarse."""
    from PySide6.QtWidgets import QLabel
    from src.ui.hardware_dialog import HardwareDialog

    calls = []
    dlg = HardwareDialog({"cpu": {"name": "CPU vieja"}, "gpus": []},
                         compatible_codecs={}, redetect_cb=lambda: calls.append(1))
    try:
        assert dlg.btn_redetect.isEnabled()
        dlg._on_redetect()
        assert calls == [1]
        # Mientras dura: botón bloqueado y aviso visible.
        assert not dlg.btn_redetect.isEnabled()
        assert "Re-detecting" in dlg.lbl_busy.text()

        # Llega el resultado -> el diálogo se repinta con los datos nuevos.
        dlg.refresh({"cpu": {"name": "CPU nueva"}, "gpus": []},
                    {"CPU": [("libx264", "H.264 (CPU)")]})
        dlg.set_busy(False)
        texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        assert any("CPU nueva" in t for t in texts)
        assert any("H.264 (CPU)" in t for t in texts)
        assert dlg.btn_redetect.isEnabled()
    finally:
        dlg.deleteLater()


def test_hardware_dialog_without_callback_disables_redetect(qapp):
    """Sin función de redetección el botón queda desactivado (no miente)."""
    from src.ui.hardware_dialog import HardwareDialog

    dlg = HardwareDialog({"cpu": {}, "gpus": []})
    try:
        assert not dlg.btn_redetect.isEnabled()
        dlg._on_redetect()  # no debe lanzar nada
    finally:
        dlg.deleteLater()


def test_hardware_dialog_fits_the_screen(qapp):
    """El diálogo de hardware tampoco puede salirse de la pantalla."""
    from PySide6.QtWidgets import QApplication, QScrollArea
    from src.ui.hardware_dialog import HardwareDialog

    codecs = {"CPU": [(f"c{i}", f"Códec {i}") for i in range(30)]}
    dlg = HardwareDialog({"cpu": {"name": "CPU"}, "gpus": []},
                         compatible_codecs=codecs)
    try:
        dlg.show()
        QApplication.processEvents()
        available = (dlg.screen() or QApplication.primaryScreen()).availableGeometry()
        assert dlg.height() <= available.height()
        assert dlg.width() <= available.width()
        assert isinstance(dlg.area, QScrollArea)
        assert dlg.btn_close.isVisible() and dlg.btn_redetect.isVisible()
    finally:
        dlg.close()


# ==--------------------------------------------------------------------==
# 5. Model-engine install dispatch (mark_installed / cancel) — no network
# ==--------------------------------------------------------------------==

class _NoOpQMessageBox:
    """Stand-in for QMessageBox that never blocks the event loop.

    Soporta tanto los metodos estaticos (question/information/critical/
    warning) como el patron de dialogo instanciado que usa el flujo de
    instalacion con variante ONNX (QMessageBox(self) + addButton + exec +
    clickedButton). Por defecto elige "PyTorch weights" para que los tests
    de instalacion .pth sigan cubriendo el flujo clasico; los tests que
    quieran la rama ONNX pueden poner ``_NoOpQMessageBox.choose_onnx =
    True``.
    """

    class _Btn:
        def __init__(self, text=""):
            self.text = text

    StandardButton = type(
        "StandardButton", (), {"Yes": object(), "Ok": object(), "Cancel": object()}
    )
    ButtonRole = type("ButtonRole", (), {"AcceptRole": 1, "ActionRole": 2})
    Icon = type("Icon", (), {"Question": 4})

    # Default: PyTorch weights (flujo clasico). Tests ONNX lo ponen a True.
    choose_onnx = False

    def __init__(self):
        self._btn_onnx = None
        self._btn_pth = None
        self._btn_cancel = self._Btn("cancel")

    def __call__(self, parent=None):
        return self

    def addButton(self, text_or_standard, role=None):
        if isinstance(text_or_standard, str):
            btn = self._Btn(text_or_standard)
            if "ONNX" in text_or_standard:
                self._btn_onnx = btn
            elif "PyTorch" in text_or_standard:
                self._btn_pth = btn
            return btn
        return self._btn_cancel

    def button(self, standard):
        return self._btn_cancel

    def setIcon(self, *a, **k):
        return

    def setWindowTitle(self, *a, **k):
        return

    def setText(self, *a, **k):
        return

    def exec(self):
        return

    def clickedButton(self):
        if self.choose_onnx:
            return self._btn_onnx or self._btn_pth
        return self._btn_pth or self._btn_onnx

    def question(self, *a, **k):
        return self.StandardButton.Yes

    def information(self, *a, **k):
        return

    def critical(self, *a, **k):
        return

    def warning(self, *a, **k):
        return


def test_engine_install_success_marks_installed(isolated_engines_state, qapp, monkeypatch):
    from src.ui import dependencies_dialog as dd
    from src.ai.engines_state import get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-realesrgan-x4plus"
    target = get_engine_dir(eid)
    os.makedirs(target, exist_ok=True)
    open(os.path.join(target, "README.md"), "w").close()
    open(os.path.join(target, "RealESRGAN_x4plus.pth"), "w").close()

    class _FakeWorker(dd.HFDownloadWorker):
        def run(self):
            self.finished_ok.emit(self.target_dir)

    monkeypatch.setattr(dd, "is_hf_hub_available", lambda: True)
    monkeypatch.setattr(dd, "HFDownloadWorker", _FakeWorker)
    monkeypatch.setattr(dd, "QMessageBox", _NoOpQMessageBox())

    dialog = dd.DependenciesDialog(initial_tab="ai_engines")
    dialog._check_timer.stop()
    try:
        dialog._on_engine_install(eid)
        for _ in range(300):
            qapp.processEvents()
            if dialog._git_worker is None:
                break
        st = get_state(eid)
        assert st["installed"] is True
        assert st["install_path"] == target
        assert dialog._git_worker is None
    finally:
        dialog.close()


def test_engine_install_without_weights_marks_failed(isolated_engines_state, qapp, monkeypatch):
    """A download that produces no weight files (code-only repo) must NOT be
    marked installed — the render would fail later with no explanation."""
    from src.ui import dependencies_dialog as dd
    from src.ai.engines_state import get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-omnisr-x4"
    target = get_engine_dir(eid)
    os.makedirs(target, exist_ok=True)
    for f in ("README.md", "train.py", "test.py"):
        open(os.path.join(target, f), "w").close()

    class _FakeWorker(dd.HFDownloadWorker):
        def run(self):
            self.finished_ok.emit(self.target_dir)

    monkeypatch.setattr(dd, "is_hf_hub_available", lambda: True)
    monkeypatch.setattr(dd, "HFDownloadWorker", _FakeWorker)
    monkeypatch.setattr(dd, "QMessageBox", _NoOpQMessageBox())

    dialog = dd.DependenciesDialog(initial_tab="ai_engines")
    dialog._check_timer.stop()
    try:
        dialog._on_engine_install(eid)
        for _ in range(300):
            qapp.processEvents()
            if dialog._git_worker is None:
                break
        st = get_state(eid)
        assert st["installed"] is False
        assert "no model weight" in (st.get("last_error") or "").lower()
        assert dialog._git_worker is None
    finally:
        dialog.close()


def test_engine_install_failure_marks_failed(isolated_engines_state, qapp, monkeypatch):
    from src.ui import dependencies_dialog as dd
    from src.ai.engines_state import get_state

    eid = "upscale-realesrgan-x4plus"

    class _FailWorker(dd.HFDownloadWorker):
        def run(self):
            self.failed.emit("simulated download boom")

    monkeypatch.setattr(dd, "is_hf_hub_available", lambda: True)
    monkeypatch.setattr(dd, "HFDownloadWorker", _FailWorker)
    monkeypatch.setattr(dd, "QMessageBox", _NoOpQMessageBox())

    dialog = dd.DependenciesDialog(initial_tab="ai_engines")
    dialog._check_timer.stop()
    try:
        dialog._on_engine_install(eid)
        for _ in range(300):
            qapp.processEvents()
            if dialog._git_worker is None:
                break
        st = get_state(eid)
        assert st["installed"] is False
        assert "simulated download boom" in (st.get("last_error") or "")
        assert dialog._git_worker is None
    finally:
        dialog.close()


def test_engine_install_onnx_variant_marks_onnx(isolated_engines_state, qapp, monkeypatch):
    """Instalar la variante ONNX directa usa OnnxFileDownloadWorker y marca
    el estado onnx_converted/onnx_path (el render usara ONNX Runtime sin
    PyTorch)."""
    from src.ui import dependencies_dialog as dd
    from src.ai.engines_state import get_state
    from src.ai.registry import get_engine_dir

    eid = "upscale-realesrgan-x4plus"
    target = get_engine_dir(eid)
    os.makedirs(os.path.join(target, "onnx"), exist_ok=True)
    onnx_path = os.path.join(target, "onnx", "model.onnx")
    open(onnx_path, "w").close()

    class _FakeOnnxWorker(dd.OnnxFileDownloadWorker):
        def run(self):
            self.finished_ok.emit(os.path.abspath(onnx_path))

    monkeypatch.setattr(dd, "is_hf_hub_available", lambda: True)
    monkeypatch.setattr(dd, "OnnxFileDownloadWorker", _FakeOnnxWorker)
    monkeypatch.setattr(dd, "QMessageBox", _NoOpQMessageBox())
    # Elegir la rama ONNX del dialogo de instalacion.
    _NoOpQMessageBox.choose_onnx = True
    try:
        dialog = dd.DependenciesDialog(initial_tab="ai_engines")
        dialog._check_timer.stop()
        try:
            dialog._on_engine_install(eid)
            for _ in range(300):
                qapp.processEvents()
                if dialog._git_worker is None:
                    break
            st = get_state(eid)
            assert st["installed"] is True, st
            assert st["onnx_converted"] is True, st
            assert st["onnx_path"] == os.path.abspath(onnx_path), st
            assert dialog._git_worker is None
        finally:
            dialog.close()
    finally:
        _NoOpQMessageBox.choose_onnx = False


def test_hf_download_worker_cancel_contract(qapp):
    """HFDownloadWorker.cancel() flips the internal cancel flag immediately."""
    from src.ai.fetcher import HFDownloadWorker

    w = HFDownloadWorker("owner/repo", "/nonexistent/target", parent=qapp)
    assert w._cancel.is_set() is False
    w.cancel()
    assert w._cancel.is_set() is True
    w.deleteLater()


def test_hf_auth_error_hint_explicitly_names_missing_api_key():
    """Un fallo de autenticación sin token debe decir que falta la API key."""
    from src.ai.fetcher import hf_auth_error_hint, is_hf_auth_error

    message = "401 Client Error: Unauthorized for url: https://huggingface.co/..."
    assert is_hf_auth_error(message) is True

    hint = hf_auth_error_hint(message, token_configured=False)
    low = hint.lower()
    assert "api token" in low
    assert "not configured" in low
    assert "preferences > behavior" in low
    assert "rejected" not in low


def test_hf_auth_error_hint_distinguishes_rejected_token_and_404_private_repo():
    from src.ai.fetcher import hf_auth_error_hint, is_hf_auth_error

    private_repo = (
        "Repository Not Found for url: https://huggingface.co/...\n"
        "If you are trying to access a private or gated repo, make sure you "
        "are authenticated."
    )
    assert is_hf_auth_error(private_repo) is True
    assert "not configured" in hf_auth_error_hint(
        private_repo, token_configured=False
    ).lower()

    rejected = hf_auth_error_hint("403 Forbidden", token_configured=True)
    assert "rejected" in rejected.lower()
    assert "not configured" not in rejected.lower()
    assert is_hf_auth_error("HTTP 500 Internal Server Error") is False
    assert hf_auth_error_hint("Download produced no output directory", False) == ""


def test_engines_tab_warns_explicitly_when_hf_token_missing(qapp, monkeypatch):
    """El catálogo debe avisar antes de intentar un modelo gated/privado."""
    import src.personal as personal
    from src.ui.engines_tab import EnginesTab

    monkeypatch.setattr(personal, "has_token", lambda: False)
    tab = EnginesTab()
    try:
        assert tab._token_warning is not None
        text = tab._token_warning.text().lower()
        assert "api token" in text
        assert "not configured" in text
        assert "preferences" in text
    finally:
        tab._timer.stop()
        tab.setParent(None)
        tab.deleteLater()
        qapp.processEvents()


def test_hf_download_environment_disables_progress_and_uses_d_drive(monkeypatch, tmp_path):
    """HF must not draw tqdm on a None stderr, and its cache must live with
    Draggy's data (not in C:\\Users\\...\\.cache)."""
    import huggingface_hub.constants as hf_constants
    from src.ai import fetcher

    monkeypatch.setenv("DRAGGY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    monkeypatch.setattr(hf_constants, "HF_HUB_DISABLE_PROGRESS_BARS", None)

    cache_dir = fetcher._configure_hf_download_environment()

    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    assert hf_constants.HF_HUB_DISABLE_PROGRESS_BARS is True
    assert cache_dir == os.path.join(
        str(tmp_path), "bin", ".cache", "huggingface", "hub"
    )
    assert os.path.isdir(cache_dir)


# ==--------------------------------------------------------------------==
# 6. GPU NVENC rescale + compress smoke test (real encode)
# ==--------------------------------------------------------------------==

def _local_ffmpeg():
    from src.ffmpeg.manager import get_local_ffmpeg_path
    p = get_local_ffmpeg_path()
    return p if p and os.path.exists(p) else None


def _has_nvenc(ffmpeg_path):
    try:
        out = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=20,
        )
    except Exception:
        return False
    return "h264_nvenc" in (out.stdout or "")


@pytest.fixture()
def nvenc_clip():
    """Generate a tiny test clip once; skip if NVENC is unavailable."""
    ffmpeg = _local_ffmpeg()
    if ffmpeg is None:
        pytest.skip("Local FFmpeg build not present")
    if not _has_nvenc(ffmpeg):
        pytest.skip("NVENC encoder not available on this FFmpeg build/GPU")

    tmp = tempfile.mkdtemp(prefix="draggy_nvenc_test_")
    clip = os.path.join(tmp, "src.mp4")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=duration=1:size=640x360:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        # The BtbN gpl build ships NVENC (and libx264), so generate the
        # source clip with NVENC either way.
        "-c:v", "h264_nvenc", "-c:a", "aac", clip,
    ]
    rc = subprocess.run(cmd, capture_output=True, timeout=60).returncode
    if rc != 0 or not os.path.exists(clip):
        shutil.rmtree(tmp, ignore_errors=True)
        pytest.skip("could not generate baseline test clip with FFmpeg")
    yield ffmpeg, clip, tmp
    shutil.rmtree(tmp, ignore_errors=True)


def test_compress_video_rescales_to_target_height_with_nvenc(nvenc_clip):
    """compress_video() must downscale to the target height and use NVENC."""
    from src.processing.pipeline import compress_video

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "out_180.mp4")
    settings = {
        "codec": "h264_nvenc",
        "resolution": "180",
        "bitrate": "600",
        "audio": "copy",
        "audio_boost": False,
        "format": "mp4",
        "preset": "medium",
        "pixel_format": "yuv420p",
    }
    ok = compress_video(ffmpeg, src, dst, settings)
    assert ok is True
    assert os.path.exists(dst) and os.path.getsize(dst) > 0

    # Probe the output with the ffprobe that ships next to the local ffmpeg
    # (in a normal user install get_video_info() would work too; here the dev
    # checkout has no primary bin/ffmpeg/ffprobe, so probe directly).
    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe.exe")
    assert os.path.exists(ffprobe), "ffprobe not shipped with FFmpeg build"
    info = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,codec_name",
         "-of", "default=noprint_wrappers=1", dst],
        capture_output=True, text=True, timeout=30,
    ).stdout
    fields = {}
    for line in info.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            fields[k.strip()] = v.strip()

    # scale=-2:180 keeps aspect ratio: 640x360 -> 320x180.
    assert fields.get("height") == "180", fields
    assert fields.get("width") == "320", fields
    assert fields.get("codec_name") == "h264", fields


def test_build_args_uses_requested_nvenc_codec():
    """build_args() must emit -c:v h264_nvenc for codec=h264_nvenc."""
    from src.ffmpeg.runner import build_args

    args = build_args("/in.mp4", "/out.mp4", {
        "codec": "h264_nvenc",
        "bitrate": "1500",
        "audio": "copy",
        "format": "mp4",
    })
    cv = args[args.index("-c:v") + 1]
    assert cv == "h264_nvenc"


def test_compress_batch_rescale_with_nvenc(nvenc_clip):
    """Batch path: rescale *several* clips to a fixed height with NVENC.

    Mirrors the '70 videos de Shin-chan' use case — same per-clip NVENC path
    run in a loop. We use a handful of small clips to keep the test fast while
    still exercising the resize + encode + probe loop.
    """
    from src.processing.pipeline import compress_video

    ffmpeg, src, tmp = nvenc_clip
    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe.exe")
    assert os.path.exists(ffprobe)

    settings = {
        "codec": "h264_nvenc",
        "resolution": "240",
        "bitrate": "500",
        "audio": "copy",
        "audio_boost": False,
        "format": "mp4",
        "preset": "medium",
        "pixel_format": "yuv420p",
    }

    n = 5
    for i in range(n):
        dst = os.path.join(tmp, "batch_%d.mp4" % i)
        ok = compress_video(ffmpeg, src, dst, settings)
        assert ok is True, "clip %d failed" % i
        assert os.path.exists(dst) and os.path.getsize(dst) > 0

        info = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,codec_name",
             "-of", "default=noprint_wrappers=1", dst],
            capture_output=True, text=True, timeout=30,
        ).stdout
        fields = {}
        for line in info.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                fields[k.strip()] = v.strip()
        # 640x360 -> scale=-2:240 -> 426x240 (426 = 640 * 240/360, even).
        assert fields.get("height") == "240", (i, fields)
        assert fields.get("codec_name") == "h264", (i, fields)

    produced = [f for f in os.listdir(tmp) if f.startswith("batch_") and f.endswith(".mp4")]
    assert len(produced) == n


# ==--------------------------------------------------------------------==
# 7. Self-contained ("caracol"): only the app-downloaded store counts
# ==--------------------------------------------------------------------==

class _evicted_module:
    """Context manager: evicts ``name`` from sys.modules for the duration of
    the test and restores the previous state afterwards, so a fake store
    package is what actually gets imported (and real runtime caches are not
    corrupted for later tests in the same session)."""

    def __init__(self, name):
        self.name = name
        self.saved = None

    def __enter__(self):
        self.saved = sys.modules.pop(self.name, None)
        return self

    def __exit__(self, *a):
        if self.saved is not None:
            sys.modules[self.name] = self.saved
        else:
            sys.modules.pop(self.name, None)


def _make_fake_store_pkg(tmp_path, name, version, with_metadata=True):
    """Create ``name`` (torch/onnxruntime) inside ``tmp_path`` with a
    matching current-CPython WHEEL tag, so the version guard accepts it."""
    store = str(tmp_path)
    pkg = os.path.join(store, name)
    os.makedirs(pkg)
    if name == "torch":
        init = "__version__ = '%s'\n" % version
    else:
        init = (
            "def get_available_providers():\n"
            "    return ['CPUExecutionProvider']\n"
        )
    with open(os.path.join(pkg, "__init__.py"), "w") as f:
        f.write(init)
    di = os.path.join(store, "%s-%s.dist-info" % (name, version))
    os.makedirs(di)
    with open(os.path.join(di, "WHEEL"), "w") as f:
        f.write("Tag: %s\n" % _current_cp_tag())
    if with_metadata:
        with open(os.path.join(di, "METADATA"), "w") as f:
            f.write(
                "Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (name, version)
            )
    return store


def test_torch_status_missing_when_only_system_torch(monkeypatch, tmp_path):
    """The venv/system has torch, the local store is empty: the app must
    report NOT installed (it never borrows the system runtime)."""
    import src.runtimes.manager as rm

    store = str(tmp_path / "empty_store")
    os.makedirs(store, exist_ok=True)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    # The assertion is about the diagnostic branch, not whether this
    # checkout happens to have torch installed globally.
    monkeypatch.setattr(rm, "_can_import_system", lambda _name: True)

    st = rm.torch_status()
    assert st["installed"] is False
    assert st["local"] is False
    assert st["version"] == "—"
    assert st["system"] is True  # diagnostic only
    assert st["install_dir"] == store


def test_torch_status_installed_when_store_has_local_copy(monkeypatch, tmp_path):
    """A real package inside the local store -> INSTALLED, local=True."""
    import src.runtimes.manager as rm

    store = _make_fake_store_pkg(tmp_path, "torch", "2.0.0-fake")
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    monkeypatch.syspath_prepend(store)

    with _evicted_module("torch"):
        st = rm.torch_status()
    assert st["installed"] is True
    assert st["local"] is True
    assert st["system"] is False
    assert st["version"] == "2.0.0-fake"
    assert st["gpu"] is False
    assert st["install_dir"] == os.path.join(store, "torch")


def test_onnx_status_installed_when_store_has_local_copy(monkeypatch, tmp_path):
    import src.runtimes.manager as rm

    store = _make_fake_store_pkg(tmp_path, "onnxruntime", "1.28.0-fake")
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    monkeypatch.syspath_prepend(store)

    with _evicted_module("onnxruntime"):
        st = rm.onnx_status()
    assert st["installed"] is True
    assert st["local"] is True
    assert st["system"] is False
    assert st["version"] == "1.28.0-fake"
    assert st["gpu"] is False
    assert st["install_dir"] == os.path.join(store, "onnxruntime")


def test_dependencies_torch_row_missing_when_only_system_copy(monkeypatch, tmp_path):
    """REGISTRY row for torch: a system-only copy must be MISSING, with a
    user-friendly message (no jargon about the bundled-runtime policy)."""
    import src.dependencies as depmod
    import src.runtimes.manager as rm

    store = str(tmp_path / "empty_store")
    os.makedirs(store, exist_ok=True)
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)

    info = depmod._pytorch_status()
    assert info["status"] == depmod.STATUS_MISSING
    assert info["install_dir"] == store
    assert "Pulsa 'Instalar'" in info["detail"]
    assert info["deletable"] is False


def test_dependencies_torch_row_installed_when_local_store_copy(monkeypatch, tmp_path):
    """REGISTRY row for torch: a copy in the local store -> INSTALLED."""
    import src.dependencies as depmod
    import src.runtimes.manager as rm

    store = _make_fake_store_pkg(tmp_path, "torch", "2.0.0-fake")
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", store)
    monkeypatch.syspath_prepend(store)

    with _evicted_module("torch"):
        info = depmod._pytorch_status()
    assert info["status"] == depmod.STATUS_INSTALLED
    assert info["install_dir"] == store
    assert info["local"] is True
    assert info["deletable"] is True


# ==--------------------------------------------------------------------==
# 8. Face restore category
# ==--------------------------------------------------------------------==

def test_face_restore_catalog_is_implemented():
    """FaceRestore must have >=3 downloadable engines, all wired (not COMING
    SOON), with slug-safe ids and dirs under bin/models/FaceRestore."""
    from src.ai.registry import CATALOG, get_engine_dir

    entries = [e for e in CATALOG if e.get("category") == "FaceRestore"]
    assert len(entries) >= 3
    for e in entries:
        assert e["is_implemented"] is True, e["engine_id"]
        assert e["hf_repo_id"], e["engine_id"]
        assert e["hf_repo_id"].startswith("http") is False  # repo_id, not url
        path = get_engine_dir(e["engine_id"])
        assert "facerestore" in path, path
    ids = {e["engine_id"] for e in entries}
    assert {"facerestore-gfpgan", "facerestore-codeformer", "facerestore-gpen-512"} <= ids


def test_face_restore_hf_repos_are_real():
    """The FaceRestore repo_ids must point at existing HuggingFace repos.

    ``TencentARC/GFPGAN`` and ``sczhou/CodeFormer`` return 404 from the
    HuggingFace API — downloads failed silently even with a valid token.
    These are the verified replacements (checked via HfApi.list_repo_files)."""
    from src.ai.registry import CATALOG_BY_ID

    expected = {
        "facerestore-gfpgan": ("nlightcho/gfpgan_v14", "GFPGANv1.4.pth"),
        "facerestore-codeformer": ("wwy/codeformer", "codeformer.pth"),
        "facerestore-gpen-512": ("akhaliq/GPEN-BFR-512", "GPEN-BFR-512.pth"),
    }
    for eid, (repo, sentinel) in expected.items():
        entry = CATALOG_BY_ID[eid]
        assert entry["hf_repo_id"] == repo, eid
        assert entry["sentinel"] == sentinel, eid


def test_workflow_maps_face_restore_node(qapp):
    """The workflow has a FaceRestore node wired to the catalog category,
    and its icon loads correctly from assets."""
    from src.ui.workflow_widget import NODE_CATEGORY, WorkflowWidget

    assert NODE_CATEGORY["FaceRestore"][0] == "FaceRestore"

    widget = WorkflowWidget()
    try:
        names = [s.name for s in widget.middle_steps]
        assert "FaceRestore" in names
        step = next(s for s in widget.middle_steps if s.name == "FaceRestore")
        assert step.category == "FaceRestore"
        # Icon now exists in assets/AI FaceRestore.png — verify it loads
        pix = step.icon_label.pixmap()
        assert pix is not None and not pix.isNull()
        # Active nodes report the category as engine key (pipeline contract).
        step.set_active(True)
        engines = widget.get_selected_engines()
        assert "FaceRestore" in engines
    finally:
        widget.deleteLater()


def test_workflow_unavailable_models_are_marked_and_not_selectable(qapp):
    """Los modelos sin loader no se ofrecen para descargar ni seleccionar.

    Denoise/Colorize/FaceRestore no tienen cargador en este build: el nodo
    debe quedar deshabilitado con un aviso explícito, sin selección parcial y
    sin botón de búsqueda. En Upscale (que sí tiene loaders) las entradas no
    ejecutables deben seguir visibles pero deshabilitadas y sin ⬇.
    """
    from src.ai.arch_specs import NOT_AVAILABLE_LABEL
    from src.ui.workflow_widget import WorkflowWidget

    widget = WorkflowWidget()
    try:
        for name in ("Denoise", "Colorize", "FaceRestore"):
            step = next(s for s in widget.middle_steps if s.name == name)
            assert step.combo.count() == 1, [
                step.combo.itemText(i) for i in range(step.combo.count())
            ]
            assert not step.combo.isEnabled()
            assert NOT_AVAILABLE_LABEL in step.combo.itemText(0).lower()
            assert step.get_selected_engine_id() == ""
            assert NOT_AVAILABLE_LABEL in step._activation_block_reason().lower()

        ups = next(s for s in widget.middle_steps if s.name == "Upscale")
        runnable = 0
        for i in range(ups.combo.count()):
            data = ups.combo.itemData(i)
            if not isinstance(data, dict):
                continue
            if data.get("supported"):
                runnable += 1
            if data.get("supported") is False:
                text = ups.combo.itemText(i)
                assert NOT_AVAILABLE_LABEL in text.lower(), text
                assert "⬇" not in text, text
                item = ups.combo.model().item(i)
                assert item is not None and not item.isEnabled(), text
        assert runnable > 0, "Upscale debe tener al menos un loader real"
    finally:
        widget.deleteLater()


def test_import_step_click_emits_import_clicked(qapp):
    """Click en la casilla Import equivale al botón "Select Videos"
    eliminado: emite ``import_clicked`` (MainWindow abre el diálogo)."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from src.ui.workflow_widget import WorkflowWidget

    widget = WorkflowWidget()
    widget.show()
    qapp.processEvents()
    fired = []
    widget.import_clicked.connect(lambda: fired.append(1))
    try:
        QTest.mouseClick(
            widget.step_import,
            Qt.MouseButton.LeftButton,
            pos=widget.step_import.rect().center(),
        )
        qapp.processEvents()
        assert fired == [1]
        # Un segundo click vuelve a emitir (idempotente).
        QTest.mouseClick(
            widget.step_import,
            Qt.MouseButton.LeftButton,
            pos=widget.step_import.rect().center(),
        )
        qapp.processEvents()
        assert fired == [1, 1]
    finally:
        widget.deleteLater()


def _upscale_widget_with_models(qapp, tmp_path, monkeypatch, engine_id, files):
    """Instala ``files`` en un engine y devuelve su nodo Upscale.

    ``files`` son ``(nombre, factor_onnx_o_None)``; ``None`` escribe basura
    para representar un fichero que no se puede inspeccionar. La caché de
    escalas se manda a tmp para no dejar basura en ``bin/.session``.
    """
    import src.ai.architectures as arch
    import src.ai.engines_state as es
    from src.ai.registry import get_engine_dir
    from src.ui.workflow_widget import WorkflowWidget

    monkeypatch.setattr(arch, "_scales_path", lambda: str(tmp_path / "scales.json"))
    monkeypatch.setattr(arch, "_SCALE_CACHE", {})

    target = get_engine_dir(engine_id)
    os.makedirs(target, exist_ok=True)
    for fname, scale in files:
        path = os.path.join(target, fname)
        if scale is None:
            with open(path, "w") as handle:
                handle.write("no es un modelo")
        else:
            _write_upscaler_onnx(path, scale)
    es.mark_installed(engine_id, install_path=target)

    widget = WorkflowWidget()
    step = next(s for s in widget.middle_steps if s.name == "Upscale")
    step.set_active(True)
    step.combo.setCurrentIndex(0)
    return widget, step


def test_workflow_scale_dropdown_only_offers_real_factors(qapp, tmp_path,
                                                          monkeypatch,
                                                          isolated_engines_state):
    """The Upscale node only offers factors an installed model can REALLY do.

    AnimeVideo v3 is a single x4 model: the catalog used to claim 2x/3x/4x
    (copied from video2x, where they are three different weights) and the
    node dutifully offered scales the network cannot produce.
    """
    widget, ups = _upscale_widget_with_models(
        qapp, tmp_path, monkeypatch, "upscale-realesr-animevideov3",
        # Un x4 cuyo nombre dice x2, para que sólo el grafo pueda responder.
        [("realesr-animevideov3-x2.onnx", 4)],
    )
    try:
        # One real factor -> nothing to choose, and NOT a dropdown with
        # invented 2x/3x entries.
        assert ups.combo_scale.count() == 1, [
            ups.combo_scale.itemText(i) for i in range(ups.combo_scale.count())]
        assert not ups.combo_scale.isEnabled()
        assert ups.combo_scale.itemText(0) == "4x"

        info = ups.get_selected_model_info()
        assert info["scale"] == 4           # read from the model, not the name
        assert info["native"] is True       # output = the model's own size
        assert info["model_path"] is not None
    finally:
        widget.deleteLater()


def test_workflow_scale_dropdown_lists_each_real_factor(qapp, tmp_path,
                                                       monkeypatch,
                                                       isolated_engines_state):
    """Several scales only show up when several installed models prove them."""
    widget, ups = _upscale_widget_with_models(
        qapp, tmp_path, monkeypatch, "upscale-omnisr-x4",
        [("OmniSR_X4_DIV2K.onnx", 4), ("OmniSR_X3_DIV2K.onnx", 3),
         # Un fichero que no se puede inspeccionar: no se ofrece nada por él.
         ("sin_escala.onnx", None)],
    )
    try:
        texts = [ups.combo_scale.itemText(i)
                 for i in range(ups.combo_scale.count())]
        assert texts == ["3x", "4x"], texts
        assert ups.combo_scale.isEnabled()

        paths = {ups.combo_scale.itemText(i): ups.combo_scale.itemData(i)
                 for i in range(ups.combo_scale.count())}
        assert paths["3x"]["model_path"].endswith("OmniSR_X3_DIV2K.onnx")
        assert paths["4x"]["model_path"].endswith("OmniSR_X4_DIV2K.onnx")
        # Cada opción es la salida nativa de su fichero: el pipeline mide
        # el frame real en vez de forzar un factor.
        assert all(v["native"] for v in paths.values())
    finally:
        widget.deleteLater()


def test_workflow_scale_dropdown_hidden_when_nothing_is_provable(qapp, tmp_path,
                                                                 monkeypatch,
                                                                 isolated_engines_state):
    """Sin escala demostrable no se ofrece ninguna: el render la mide."""
    widget, ups = _upscale_widget_with_models(
        qapp, tmp_path, monkeypatch, "upscale-omnisr-x4",
        [("modelo.onnx", None)],
    )
    try:
        assert ups.combo_scale.isHidden()
        info = ups.get_selected_model_info()
        # native=True: sin escala conocida, el pipeline mide el frame real.
        assert info["native"] is True
        assert info["scale"] == 1
    finally:
        widget.deleteLater()


def test_import_step_video_paths_from_mime(tmp_path):
    """video_paths_from_mime extrae solo URLs locales con extensión de
    video y que existen en disco, en orden de arrastre."""
    from PySide6.QtCore import QMimeData, QUrl
    from src.ui.workflow_widget import video_paths_from_mime

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"x")
    text = tmp_path / "notes.txt"
    text.write_bytes(b"x")
    missing_mkv = tmp_path / "missing.mkv"

    mime = QMimeData()
    mime.setUrls([
        QUrl.fromLocalFile(str(vid)),
        QUrl.fromLocalFile(str(text)),
        QUrl("https://huggingface.co/owner/4x-UltraSharp"),
        QUrl.fromLocalFile(str(missing_mkv)),
    ])
    # QUrl.fromLocalFile normaliza a "/"; comparamos con normpath.
    out = [os.path.normpath(p) for p in video_paths_from_mime(mime)]
    assert out == [str(vid)]
    assert video_paths_from_mime(QMimeData()) == []


def test_import_step_drop_event_emits_video_dropped(qapp, tmp_path):
    """Un drop real de videos sobre la casilla Import emite
    ``video_dropped`` con las rutas válidas y rechaza archivos no-video."""
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from src.ui.workflow_widget import WorkflowWidget

    vid = tmp_path / "movie.mkv"
    vid.write_bytes(b"x")

    widget = WorkflowWidget()
    try:
        got = []
        widget.video_dropped.connect(got.append)

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(vid))])
        event = QDropEvent(
            QPointF(10, 10),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        widget.step_import.dropEvent(event)
        assert [os.path.normpath(p) for p in got[0]] == [str(vid)]

        # Un drop sin videos no emite nada.
        bad = QMimeData()
        bad.setUrls([QUrl.fromLocalFile(str(tmp_path / "x.txt"))])
        event_bad = QDropEvent(
            QPointF(10, 10),
            Qt.DropAction.CopyAction,
            bad,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        widget.step_import.dropEvent(event_bad)
        assert len(got) == 1  # el drop sin videos no emite nada
    finally:
        widget.deleteLater()


def test_main_window_accepts_dropped_video_paths(qapp, tmp_path, monkeypatch):
    """El handler de drag & drop de MainWindow fija la selección igual que
    el diálogo: filtra inexistentes y actualiza input_paths/input_path."""
    from src.ui.main_window import MainWindow

    vid = tmp_path / "a.mp4"
    vid.write_bytes(b"x")

    mw = MainWindow.__new__(MainWindow)
    mw.input_path = None
    mw.input_paths = []
    _ui_button_stub(mw)
    mw.worker = None
    mw.preview_worker = None
    statuses = []
    mw.status_label = type("L", (), {"setText": lambda self, t: statuses.append(t)})()
    updates = []
    mw._update_original_bitrate = lambda p: updates.append(p)

    mw._on_video_dropped([str(vid), str(tmp_path / "nope.mkv")])
    assert mw.input_paths == [str(vid)]
    assert mw.input_path == str(vid)
    assert statuses == ["Selected: a.mp4"]
    assert updates == [str(vid)]


def test_main_window_window_level_drop_imports_videos(qapp, tmp_path):
    """Soltar un video en cualquier punto de la ventana principal (no solo
    sobre la casilla Import) lo importa igual que el drop de la casilla."""
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from src.ui.main_window import MainWindow

    vid = tmp_path / "window.mov"
    vid.write_bytes(b"x")

    mw = MainWindow.__new__(MainWindow)
    mw.input_path = None
    mw.input_paths = []
    _ui_button_stub(mw)
    mw.worker = None
    mw.preview_worker = None
    statuses = []
    mw.status_label = type("L", (), {"setText": lambda self, t: statuses.append(t)})()
    updates = []
    mw._update_original_bitrate = lambda p: updates.append(p)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(vid))])
    event = QDropEvent(
        QPointF(10, 10),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    mw.dropEvent(event)
    assert [os.path.normpath(p) for p in mw.input_paths] == [str(vid)]
    assert os.path.normpath(mw.input_path) == str(vid)
    assert statuses == ["Selected: window.mov"]
    assert [os.path.normpath(p) for p in updates] == [str(vid)]

    # Un drop sin videos (p.ej. un .txt) se ignora en la ventana.
    txt = tmp_path / "x.txt"
    txt.write_bytes(b"x")
    bad = QMimeData()
    bad.setUrls([QUrl.fromLocalFile(str(txt))])
    event_bad = QDropEvent(
        QPointF(10, 10),
        Qt.DropAction.CopyAction,
        bad,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    mw.dropEvent(event_bad)
    assert len(mw.input_paths) == 1  # el drop no-video no cambia la selección


def test_main_window_drag_overlay_toggles(tmp_path):
    """El overlay de drop a ventana completa se muestra al entrar un video
    y se oculta al salir o al soltar (cableado de los handlers)."""
    from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent
    from src.ui.main_window import MainWindow

    vid = tmp_path / "a.mp4"
    vid.write_bytes(b"x")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(vid))])

    mw = MainWindow.__new__(MainWindow)
    calls = []
    mw._show_drop_overlay = lambda: calls.append("show")
    mw._hide_drop_overlay = lambda: calls.append("hide")
    mw._accept_video_paths = lambda paths: calls.append("accept")

    enter = QDragEnterEvent(
        QPoint(10, 10),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    mw.dragEnterEvent(enter)
    assert enter.isAccepted()
    assert calls == ["show"]

    mw.dragLeaveEvent(QDragLeaveEvent())
    assert calls == ["show", "hide"]

    drop = QDropEvent(
        QPointF(10, 10),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    mw.dropEvent(drop)
    assert drop.isAccepted()
    assert calls == ["show", "hide", "hide", "accept"]


def test_is_windows_elevated_returns_bool():
    """El detector de elevación devuelve un bool y nunca lanza; en
    plataformas no-Windows siempre es False."""
    from src.utils.helpers import is_windows_elevated

    assert is_windows_elevated() in (True, False)
    if sys.platform != "win32":
        assert is_windows_elevated() is False


def test_main_window_elevation_banner(monkeypatch):
    """El banner de elevación solo se crea cuando la app corre como admin."""
    from PySide6.QtWidgets import QLabel
    from src.ui.main_window import MainWindow

    # No elevado -> sin banner.
    monkeypatch.setattr("src.ui.main_window.is_windows_elevated", lambda: False)
    assert MainWindow._build_elevation_warning_banner() is None

    # Elevado -> banner QLabel con el aviso UIPI.
    monkeypatch.setattr("src.ui.main_window.is_windows_elevated", lambda: True)
    banner = MainWindow._build_elevation_warning_banner()
    assert isinstance(banner, QLabel)
    assert "UIPI" in banner.text()


def test_detect_linux_container(monkeypatch):
    """El detector distingue Flatpak (sandbox) de AppImage (no aislado)."""
    from src.utils.helpers import detect_linux_container

    for var in ("FLATPAK_ID", "FLATPAK_SANDBOX_DIR", "APPIMAGE", "APPDIR"):
        monkeypatch.delenv(var, raising=False)
    assert detect_linux_container() is None

    monkeypatch.setenv("FLATPAK_ID", "com.draggyencoder.DraggyEncoder")
    assert detect_linux_container() == "flatpak"
    monkeypatch.delenv("FLATPAK_ID")

    monkeypatch.setenv("APPIMAGE", "/tmp/DraggyEncoder.AppImage")
    assert detect_linux_container() == "appimage"


def test_main_window_sandbox_banner(monkeypatch):
    """El aviso de sandbox solo aparece en Flatpak; AppImage no está aislado."""
    from PySide6.QtWidgets import QLabel
    from src.ui.main_window import MainWindow

    monkeypatch.setattr("src.ui.main_window.detect_linux_container", lambda: None)
    assert MainWindow._build_sandbox_warning_banner() is None

    monkeypatch.setattr("src.ui.main_window.detect_linux_container", lambda: "appimage")
    assert MainWindow._build_sandbox_warning_banner() is None

    monkeypatch.setattr("src.ui.main_window.detect_linux_container", lambda: "flatpak")
    banner = MainWindow._build_sandbox_warning_banner()
    assert isinstance(banner, QLabel)
    assert "Flatpak" in banner.text()


def test_windows_app_user_model_id_calls_native_api(monkeypatch):
    """El AppUserModelID se registra en Windows para que la taskbar use el
    icono de la app en vez del genérico de python.exe/bootloader."""
    import types
    import src.app as appmod

    calls = []

    class _Shell32:
        @staticmethod
        def SetCurrentProcessExplicitAppUserModelID(app_id):
            calls.append(app_id)

    fake_ctypes = types.SimpleNamespace(
        windll=types.SimpleNamespace(shell32=_Shell32()),
    )
    monkeypatch.setitem(sys.modules, "ctypes", fake_ctypes)
    monkeypatch.setattr(appmod.sys, "platform", "win32")
    appmod._set_windows_app_user_model_id()
    assert calls == ["com.draggyencoder.DraggyEncoder"]


def test_windows_app_user_model_id_swallows_native_errors(monkeypatch):
    """Un fallo de la API nativa no debe romper el arranque."""
    import types
    import src.app as appmod

    class _Shell32:
        @staticmethod
        def SetCurrentProcessExplicitAppUserModelID(app_id):
            raise OSError("no shell32")

    fake_ctypes = types.SimpleNamespace(
        windll=types.SimpleNamespace(shell32=_Shell32()),
    )
    monkeypatch.setitem(sys.modules, "ctypes", fake_ctypes)
    monkeypatch.setattr(appmod.sys, "platform", "win32")
    assert appmod._set_windows_app_user_model_id() is None


def test_compress_video_audio_boost_reports_real_phases(monkeypatch, tmp_path):
    """Con audio boost, la ruta estándar debe marcar 'Audio boost' activa
    desde la medición y avanzar 'Compress' (y 'Audio') durante el encode,
    en vez de quedarse pegada en 'Analyzing audio levels...' hasta el final."""
    import src.processing.pipeline as pl

    events = []
    statuses = []
    progress = []

    staged = tmp_path / "staged.mp4"
    staged.write_bytes(b"x")

    monkeypatch.setattr(pl, "validate_render_preflight", lambda *a, **k: [])
    monkeypatch.setattr(pl, "_get_duration_seconds", lambda *a, **k: 10.0)
    monkeypatch.setattr(
        pl, "_measure_if_needed",
        lambda *a, **k: {
            "input_i": "-24", "input_tp": "-1.5", "input_lra": "11",
            "input_thresh": "-40", "target_offset": "0",
        },
    )
    monkeypatch.setattr(pl, "_make_temp_output_path", lambda p: str(staged))
    monkeypatch.setattr(pl, "build_args", lambda *a, **k: ["-y", "in", "out"])

    def _fake_run(ffmpeg_path, args, progress_callback=None, abort_event=None,
                  on_process=None, supervisor=None):
        progress_callback(50)
        progress_callback(100)
        return True

    monkeypatch.setattr(pl, "run_ffmpeg", _fake_run)
    monkeypatch.setattr(pl, "validate_render_output", lambda *a, **k: (True, ""))

    settings = {
        "audio": "copy", "audio_boost": True, "codec": "libx264",
        "format": "mp4", "bitrate": 1500, "resolution": "original",
    }
    ok = pl.compress_video(
        "ffmpeg", str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4"),
        settings,
        progress_callback=lambda p: progress.append(p),
        status_callback=lambda m: statuses.append(m),
        phase_cb=lambda ev: events.append((ev["id"], ev["ev"], ev.get("pct"))),
    )
    assert ok is True

    audio = [e for e in events if e[0] == "audio"]
    compress = [e for e in events if e[0] == "compress"]
    measure = [e for e in events if e[0] == "measure"]

    # La fase de audio ya no es un flash start(100)+end: arranca en 0.
    assert audio[0] == ("audio", "start", 0)
    # La medición loudnorm es una fase PROPIA que termina antes del encode.
    assert measure[0] == ("measure", "start", 0)
    assert measure[-1][1] == "end"
    # El encode avanza ambas fases (boost + compresión van a la vez).
    assert ("compress", "progress", 50) in compress
    assert ("audio", "progress", 50) in audio
    # Ambas fases terminan.
    assert compress[-1][1] == "end"
    assert audio[-1][1] == "end"
    # El status ya no se queda en "Analyzing audio levels...".
    assert statuses[-1] == "Compressing video + boosting audio..."
    assert progress == [50, 100]


def test_compress_video_without_boost_has_no_audio_phase(monkeypatch, tmp_path):
    """Sin audio boost no debe emitirse ninguna fase de audio."""
    import src.processing.pipeline as pl

    events = []
    statuses = []

    staged = tmp_path / "staged.mp4"
    staged.write_bytes(b"x")

    monkeypatch.setattr(pl, "validate_render_preflight", lambda *a, **k: [])
    monkeypatch.setattr(pl, "_get_duration_seconds", lambda *a, **k: 10.0)
    monkeypatch.setattr(pl, "_make_temp_output_path", lambda p: str(staged))
    monkeypatch.setattr(pl, "build_args", lambda *a, **k: ["-y", "in", "out"])

    def _fake_run(*a, **k):
        if k.get("progress_callback"):
            k["progress_callback"](70)
        return True

    monkeypatch.setattr(pl, "run_ffmpeg", _fake_run)
    monkeypatch.setattr(pl, "validate_render_output", lambda *a, **k: (True, ""))

    settings = {
        "audio": "copy", "audio_boost": False, "codec": "libx264",
        "format": "mp4", "bitrate": 1500, "resolution": "original",
    }
    ok = pl.compress_video(
        "ffmpeg", str(tmp_path / "in.mp4"), str(tmp_path / "out.mp4"),
        settings,
        status_callback=lambda m: statuses.append(m),
        phase_cb=lambda ev: events.append((ev["id"], ev["ev"], ev.get("pct"))),
    )
    assert ok is True
    assert all(e[0] != "audio" for e in events)
    assert statuses[-1] == "Compressing video..."


def test_measure_bounds_short_clip_is_exact():
    from src.processing.pipeline import _measure_bounds

    # Ventana que cabe en el techo -> medición exacta (sin cambios).
    assert _measure_bounds(None, None, 60.0) == (None, None)
    assert _measure_bounds(10.0, 20.0, 60.0) == (10.0, 20.0)


def test_measure_bounds_long_clip_uses_middle_window():
    from src.processing.pipeline import _measure_bounds

    # 1 hora con cap de 600s -> ventana central de 600s.
    ms, me = _measure_bounds(None, None, 3600.0, cap=600.0)
    assert ms == 1500.0 and me == 2100.0

    # Con recorte explícito, la ventana central queda dentro del recorte.
    ms, me = _measure_bounds(100.0, 2200.0, 3600.0, cap=600.0)
    assert me - ms == 600.0
    assert ms >= 100.0 and me <= 2200.0


def test_list_all_has_face_restore_slot(isolated_engines_state):
    """The Dependencies REGISTRY exposes a FaceRestore model slot that
    reports honestly against the empty models dir."""
    from src import dependencies as depmod

    slots = {e["id"]: e for e in depmod.REGISTRY if e.get("kind") == depmod.KIND_MODEL}
    assert "face_restore_models" in slots

    info = depmod._slot_status(
        "Face restoration models",
        "FaceRestore",
        str(isolated_engines_state / "models" / "facerestore"),
        depmod.KIND_MODEL,
    )
    assert info["status"] == depmod.STATUS_MISSING
    assert info["kind"] == depmod.KIND_MODEL


# ==--------------------------------------------------------------------==
# 9. System info (OS + Python interpreter) in Hardware Info
# ==--------------------------------------------------------------------==

def test_hardware_summary_includes_os_and_python():
    """get_hardware_summary must report the OS and the running interpreter,
    on Windows and on Linux alike."""
    import platform as _platform
    from src.hardware.detector import get_hardware_summary

    info = get_hardware_summary()

    assert isinstance(info.get("os"), str) and info["os"]
    expected_prefix = (
        "Windows" if _platform.system() == "Windows" else _platform.system().lower()
    )
    assert info["os"].lower().startswith(expected_prefix.lower())
    assert info.get("machine")

    py = info.get("python", {})
    assert py.get("version") == sys.version.split()[0]
    assert py.get("bits") in (32, 64)
    assert py.get("executable") and os.path.basename(py["executable"]).lower() in (
        "python.exe",
        "python",
    )


def _run_startup_worker(monkeypatch, hardware_fn, ffmpeg_fn, codecs_fn):
    """Ejecuta StartupWorker.run() con las tres fases parcheadas y devuelve
    el dict estructurado emitido por startup_finished.

    Los instaladores de runtimes de IA se neutralizan en ``runtimes.manager``
    (que es de donde ``StartupWorker`` los importa de forma perezosa): con un
    store sin runtime, el auto-install del arranque se pondría a DESCARGAR
    PyTorch de verdad (GB y minutos de red) dentro de un test unitario. El
    instalador es el punto por el que pasa toda descarga, así que bloqueándolo
    el arranque se comporta como en un equipo sin red, que es un caso
    soportado y no fatal.
    """
    import src.app as appmod
    import src.runtimes.manager as rm

    monkeypatch.setattr(appmod, "get_hardware_summary", hardware_fn)
    monkeypatch.setattr(appmod, "ensure_ffmpeg", ffmpeg_fn)
    monkeypatch.setattr(appmod, "test_all_codecs", codecs_fn)

    def _no_download(*args, **kwargs):
        raise RuntimeError("descarga de runtimes deshabilitada en tests")

    monkeypatch.setattr(rm, "install_onnxruntime", _no_download)
    monkeypatch.setattr(rm, "install_pytorch", _no_download)

    worker = appmod.StartupWorker()
    results = []
    worker.startup_finished.connect(results.append)
    worker.run()
    assert len(results) == 1
    return results[0]


def test_startup_worker_hardware_failure_is_non_fatal(qapp, monkeypatch, isolated_runtime):
    """Un fallo de detección de hardware NO debe abortar el arranque ni
    traducirse a 'FFmpeg Error': phase=ok con hardware_error informado."""
    def _hw():
        raise RuntimeError("nvidia-smi exploded")

    result = _run_startup_worker(
        monkeypatch,
        _hw,
        lambda progress_callback=None: "/fake/ffmpeg",
        lambda ffmpeg_path, progress_callback=None: {"CPU": [("libx264", "H.264")]},
    )
    assert result["phase"] == "ok"
    assert result["ffmpeg_path"] == "/fake/ffmpeg"
    assert result["hardware_info"] == {}
    assert result["hardware_error"]
    assert result["compatible_codecs"] == {"CPU": [("libx264", "H.264")]}


def test_startup_worker_ffmpeg_failure_is_fatal(qapp, monkeypatch, isolated_runtime):
    """Sin FFmpeg el resultado es phase='ffmpeg' y ffmpeg_path=None."""
    result = _run_startup_worker(
        monkeypatch,
        lambda: {"cpu": "x"},
        lambda progress_callback=None: None,
        lambda ffmpeg_path, progress_callback=None: {},
    )
    assert result["phase"] == "ffmpeg"
    assert result["ffmpeg_path"] is None


def test_startup_worker_codec_failure_is_non_fatal(qapp, monkeypatch, isolated_runtime):
    """Un fallo del test de codecs degrada (lista vacía) sin abortar:
    phase=ok con codecs_error informado."""
    def _codecs(ffmpeg_path, progress_callback=None):
        raise RuntimeError("codec probe crashed")

    result = _run_startup_worker(
        monkeypatch,
        lambda: {"cpu": "x"},
        lambda progress_callback=None: "/fake/ffmpeg",
        _codecs,
    )
    assert result["phase"] == "ok"
    assert result["ffmpeg_path"] == "/fake/ffmpeg"
    assert result["codecs_error"]
    assert result["compatible_codecs"] == {}


def test_startup_worker_generic_failure_reports_startup_phase(qapp, monkeypatch, isolated_runtime):
    """Un fallo no atribuible a hardware/ffmpeg/codecs se marca phase='startup'
    con el error, no como 'FFmpeg Error'."""
    def _ff(progress_callback=None):
        raise RuntimeError("unexpected boom")

    result = _run_startup_worker(
        monkeypatch,
        lambda: {"cpu": "x"},
        _ff,
        lambda ffmpeg_path, progress_callback=None: {},
    )
    assert result["phase"] == "startup"
    assert result["error"]
    assert result["ffmpeg_path"] is None


def test_on_finished_hardware_warning_not_ffmpeg_error(qapp, monkeypatch):
    """_on_finished con phase=ok y hardware_error muestra el warning
    'Hardware Detection Failed' y arranca la MainWindow, sin traducir el
    fallo a un diálogo crítico 'FFmpeg Error'."""
    import src.app as appmod
    from PySide6 import QtWidgets as qtw

    calls = []

    class _Rec:
        @staticmethod
        def critical(parent, title, text):
            calls.append(("critical", title, text))

        @staticmethod
        def warning(parent, title, text):
            calls.append(("warning", title, text))

    monkeypatch.setattr(qtw, "QMessageBox", _Rec)

    def _fake_exit(code=0):
        calls.append(("exit", code))
        raise SystemExit(code)

    monkeypatch.setattr(appmod.sys, "exit", _fake_exit)

    class _FakeWindow:
        def show(self):
            pass

    window_obj = _FakeWindow()
    captured = {}

    def _fake_main_window(ffmpeg_path, hardware_info, compatible_codecs):
        captured["ffmpeg_path"] = ffmpeg_path
        captured["hardware_info"] = hardware_info
        captured["compatible_codecs"] = compatible_codecs
        return window_obj

    monkeypatch.setattr(appmod, "MainWindow", _fake_main_window)

    app = object.__new__(appmod.DraggyEncoderApp)

    class _Loading:
        def close(self):
            pass

    app.loading = _Loading()

    app._on_finished({
        "phase": "ok",
        "ffmpeg_path": "/fake/ffmpeg",
        "hardware_info": {},
        "compatible_codecs": {"CPU": [("libx264", "H.264")]},
        "error": None,
        "hardware_error": "nvidia-smi exploded",
        "codecs_error": None,
    })

    titles = [c[1] for c in calls]
    assert "FFmpeg Error" not in titles
    assert ("warning", "Hardware Detection Failed") in [
        (c[0], c[1]) for c in calls
    ]
    assert app.window is window_obj
    assert captured["ffmpeg_path"] == "/fake/ffmpeg"
    assert captured["compatible_codecs"] == {"CPU": [("libx264", "H.264")]}


def test_on_finished_ffmpeg_failure_still_critical(qapp, monkeypatch):
    """El caso realmente fatal (sin FFmpeg) SÍ debe mostrar 'FFmpeg Error'
    y terminar con exit 1."""
    import src.app as appmod
    from PySide6 import QtWidgets as qtw

    calls = []

    class _Rec:
        @staticmethod
        def critical(parent, title, text):
            calls.append(("critical", title, text))

    monkeypatch.setattr(qtw, "QMessageBox", _Rec)

    def _fake_exit(code=0):
        calls.append(("exit", code))
        raise SystemExit(code)

    monkeypatch.setattr(appmod.sys, "exit", _fake_exit)

    def _fail_main_window(*a, **k):
        raise AssertionError("MainWindow must not be built")

    monkeypatch.setattr(appmod, "MainWindow", _fail_main_window)

    app = object.__new__(appmod.DraggyEncoderApp)

    class _Loading:
        def close(self):
            pass

    app.loading = _Loading()

    with pytest.raises(SystemExit):
        app._on_finished({
            "phase": "ffmpeg",
            "ffmpeg_path": None,
            "hardware_info": {},
            "compatible_codecs": {},
            "error": None,
            "hardware_error": None,
            "codecs_error": None,
        })

    assert ("critical", "FFmpeg Error") in [(c[0], c[1]) for c in calls]
    assert ("exit", 1) in calls


@pytest.fixture()
def main_module():
    """Importa main.py (activa logging centralizado + excepthook) y restaura
    el excepthook original al terminar, para no dejar el hook de GUI activo
    en el resto de la suite (podría bloquearse esperando un clic)."""
    original_excepthook = sys.excepthook
    import main as mainmod
    try:
        yield mainmod
    finally:
        sys.excepthook = original_excepthook


def _make_exc_info(message):
    try:
        raise RuntimeError(message)
    except RuntimeError:
        return sys.exc_info()


def test_main_excepthook_logs_traceback_to_app_log(main_module, monkeypatch):
    """El excepthook vuelca el traceback completo a bin/logs/app.log."""
    marker = f"boom-log-{os.getpid()}-{time.monotonic_ns()}"
    monkeypatch.setattr(sys, "argv", ["main.py", "--selftest"])  # sin diálogo
    log_path = main_module._APP_LOG_PATH
    assert log_path, "app.log path should be resolved"

    main_module._uncaught_exception(*_make_exc_info(marker))

    with open(log_path, "r", encoding="utf-8") as fh:
        content = fh.read()
    assert marker in content
    assert "Unhandled exception:" in content


def test_main_excepthook_skips_dialog_in_selftest(main_module, monkeypatch):
    """En --selftest el hook solo registra; nunca muestra un diálogo
    (evita colgar el CI headless esperando un clic)."""
    from PySide6 import QtWidgets as qtw

    calls = []

    class _Rec:
        @staticmethod
        def critical(parent, title, text):
            calls.append((title, text))

    monkeypatch.setattr(qtw, "QMessageBox", _Rec)
    monkeypatch.setattr(sys, "argv", ["main.py", "--selftest"])

    main_module._uncaught_exception(*_make_exc_info("boom-selftest"))

    assert calls == []


def test_main_excepthook_shows_dialog_with_log_path(main_module, qapp, monkeypatch):
    """En modo GUI el hook muestra un diálogo crítico con la ruta del log."""
    from PySide6 import QtWidgets as qtw

    calls = []

    class _Rec:
        @staticmethod
        def critical(parent, title, text):
            calls.append((title, text))

    monkeypatch.setattr(qtw, "QMessageBox", _Rec)
    monkeypatch.setattr(sys, "argv", ["draggy"])

    main_module._uncaught_exception(*_make_exc_info("boom-gui"))

    assert len(calls) == 1
    title, text = calls[0]
    assert "Unexpected Error" in title
    assert "app.log" in text


def test_main_excepthook_crash_report_flag_opens_issue(main_module, qapp, monkeypatch):
    """Con --crash-report, tras el diálogo el hook abre el issue pre-rellenado
    pasándole el traceback completo."""
    from PySide6 import QtWidgets as qtw
    import src.crash_report as cr

    class _Rec:
        @staticmethod
        def critical(parent, title, text):
            pass

    monkeypatch.setattr(qtw, "QMessageBox", _Rec)
    monkeypatch.setattr(sys, "argv", ["draggy", "--crash-report"])
    reported = []
    monkeypatch.setattr(
        cr, "open_crash_report", lambda exc_text="": reported.append(exc_text)
    )

    main_module._uncaught_exception(*_make_exc_info("boom-crash-report"))

    assert len(reported) == 1
    assert "boom-crash-report" in reported[0]


def test_crash_report_build_issue_url(monkeypatch, tmp_path):
    """build_issue_url genera un /issues/new pre-rellenado con título, system
    context y el tail de app.log/faulthandler.log."""
    import src.crash_report as cr
    from urllib.parse import parse_qs, urlparse

    monkeypatch.setattr(cr, "get_logs_dir", lambda: str(tmp_path))
    (tmp_path / "app.log").write_text("hello crash\n" * 100, encoding="utf-8")
    (tmp_path / "faulthandler.log").write_text(
        "Fatal Python error: segfault\n", encoding="utf-8"
    )

    url = cr.build_issue_url("RuntimeError: boom")

    parsed = urlparse(url)
    assert parsed.path.endswith("/issues/new")
    qs = parse_qs(parsed.query)
    assert qs["title"][0] == "Crash report: RuntimeError: boom"
    body = qs["body"][0]
    assert "## What happened" in body
    assert "RuntimeError: boom" in body
    assert "## System" in body
    assert "App version:" in body
    assert "hello crash" in body
    assert "Fatal Python error: segfault" in body


def test_crash_report_read_tail(tmp_path):
    """_read_tail devuelve los últimos N chars y '' para ficheros ausentes."""
    import src.crash_report as cr

    p = tmp_path / "tail.txt"
    content = "abcdefghij" * 100  # 1000 chars
    p.write_text(content, encoding="utf-8")

    assert cr._read_tail(str(p), 50) == content[-50:]
    assert cr._read_tail(str(tmp_path / "missing.txt"), 50) == ""


def test_crash_report_open_calls_webbrowser(monkeypatch, tmp_path):
    """open_crash_report abre el navegador con la URL y la devuelve."""
    import src.crash_report as cr

    opened = []
    monkeypatch.setattr(cr, "get_logs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(cr.webbrowser, "open", lambda url: opened.append(url))

    url = cr.open_crash_report("boom")

    assert opened == [url]
    assert url.startswith(
        "https://github.com/thedevil4k/Draggy-Encoder/issues/new"
    )


def test_log_backup_archive_file(monkeypatch, tmp_path):
    """archive_file copia a bin/logs/backup con nombre prefix-timestamp."""
    import src.log_backup as lb

    monkeypatch.setattr(lb, "get_logs_dir", lambda: str(tmp_path))

    src = tmp_path / "app.log"
    src.write_text("crash data", encoding="utf-8")

    dest = lb.archive_file(str(src), "app")

    assert dest and os.path.isfile(dest)
    assert (tmp_path / "backup").exists()
    assert open(dest, encoding="utf-8").read() == "crash data"
    assert lb.archive_file(str(tmp_path / "missing.log"), "app") is None


def test_log_backup_rotate_keeps_newest(monkeypatch, tmp_path):
    """rotate deja los últimos N respaldos (orden lexicográfico = cronológico)."""
    import src.log_backup as lb

    monkeypatch.setattr(lb, "get_logs_dir", lambda: str(tmp_path))

    backup = tmp_path / "backup"
    backup.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        (backup / f"app-20240101-000000-{i:06d}.log").write_text(
            "x", encoding="utf-8"
        )

    lb.rotate("app", keep=3)

    remaining = sorted(backup.glob("app-*.log"))
    assert [p.name for p in remaining] == [
        "app-20240101-000000-000007.log",
        "app-20240101-000000-000008.log",
        "app-20240101-000000-000009.log",
    ]


def test_log_backup_rotating_handler_archives_oldest(monkeypatch, tmp_path):
    """Al rotar, BackupRotatingFileHandler archiva el app.log.N más antiguo
    (que la rotación normal borraría) en backup/ antes de perderlo."""
    import logging
    import src.log_backup as lb

    monkeypatch.setattr(lb, "get_logs_dir", lambda: str(tmp_path))

    handler = lb.BackupRotatingFileHandler(
        str(tmp_path / "app.log"),
        maxBytes=300,
        backupCount=2,
        encoding="utf-8",
        backup_prefix="app",
        keep=100,  # alto para que el test no rote los archivos a medio camino
    )
    logger = logging.getLogger("test_backup_rollover")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        for i in range(80):
            logger.info("line %04d %s", i, "x" * 60)
    finally:
        logger.removeHandler(handler)
        handler.close()

    backups = sorted((tmp_path / "backup").glob("app-*.log"))
    assert backups, "el rollover debió archivar el app.log.N más antiguo"
    content = backups[0].read_text(encoding="utf-8")
    assert "line 0000" in content


def test_log_backup_stats_and_clear(monkeypatch, tmp_path):
    """backup_stats cuenta ficheros y suma bytes; clear_backups los borra."""
    import src.log_backup as lb

    monkeypatch.setattr(lb, "get_logs_dir", lambda: str(tmp_path))

    backup = tmp_path / "backup"
    backup.mkdir(parents=True, exist_ok=True)
    (backup / "app-1.log").write_bytes(b"x" * 100)
    (backup / "faulthandler-1.log").write_bytes(b"y" * 50)

    num, total = lb.backup_stats()
    assert num == 2
    assert total == 150

    assert lb.clear_backups() == 2
    assert lb.backup_stats() == (0, 0)
    assert lb.clear_backups() == 0  # idempotente


def test_system_summary_windows_family_by_build():
    """Windows 10 vs Windows 11 label is decided by the build number."""
    from src.hardware.detector import get_system_summary

    summary = get_system_summary()
    os_name = summary["os_name"]

    # En Windows real el nombre debe derivar del build; en Linux/macOS el
    # nombre es el del sistema. Ambas rutas dejan os_name poblado.
    assert os_name
    if summary["os_name"].startswith("Windows"):
        assert summary["os"].startswith("Windows")
        assert "(" in summary["os"]  # incluye el release p.ej. (10.0.26100)


def test_hardware_dialog_shows_os_and_python(qapp):
    """The Hardware Info dialog renders OS + Python interpreter lines."""
    from PySide6.QtWidgets import QLabel
    from src.ui.hardware_dialog import HardwareDialog

    info = {
        "cpu": {"name": "Test CPU", "cores": 4, "threads": 8},
        "gpus": [],
        "recommended_device": "CPU",
        "os": "Windows 11 (10.0.26100)",
        "machine": "AMD64",
        "python": {"version": "3.11.15", "executable": r"C:\venv\python.exe", "bits": 64},
    }
    dlg = HardwareDialog(info)
    try:
        texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        assert any("Windows 11 (10.0.26100) · AMD64" in t for t in texts)
        # Los labels de Python usan rich text (<b>…</b>), así que comprobamos
        # los fragmentos por separado.
        assert any("Python interpreter" in t and "3.11.15 (64-bit)" in t for t in texts)
        # La ruta va en un campo de sólo lectura (una etiqueta con la ruta
        # entera fijaba el ancho mínimo del diálogo), así que se busca ahí.
        from PySide6.QtWidgets import QLineEdit
        paths = [edit.text() for edit in dlg.findChildren(QLineEdit)]
        assert any(r"C:\venv\python.exe" in t for t in paths)
    finally:
        dlg.deleteLater()


def test_hardware_dialog_shows_elevation(qapp, monkeypatch):
    """The Hardware Info dialog renders the Elevation/UIPI status line."""
    from PySide6.QtWidgets import QLabel
    import src.ui.hardware_dialog as hd

    info = {
        "cpu": {"name": "Test CPU", "cores": 4, "threads": 8},
        "gpus": [],
        "recommended_device": "CPU",
        "os": "Windows 11 (10.0.26100)",
        "machine": "AMD64",
        "python": {"version": "3.11.15", "executable": r"C:\venv\python.exe", "bits": 64},
    }

    # No Windows -> N/A.
    monkeypatch.setattr(hd.sys, "platform", "linux")
    dlg = hd.HardwareDialog(info)
    try:
        texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        assert any("Elevation" in t and "not Windows" in t for t in texts)
    finally:
        dlg.deleteLater()

    # Windows elevado -> drag & drop bloqueado (UIPI).
    monkeypatch.setattr(hd.sys, "platform", "win32")
    monkeypatch.setattr(hd, "is_windows_elevated", lambda: True)
    dlg2 = hd.HardwareDialog(info)
    try:
        texts = [lbl.text() for lbl in dlg2.findChildren(QLabel)]
        assert any("Elevation" in t and "UIPI" in t for t in texts)
    finally:
        dlg2.deleteLater()

    # Windows sin elevación -> drag & drop disponible.
    monkeypatch.setattr(hd, "is_windows_elevated", lambda: False)
    dlg3 = hd.HardwareDialog(info)
    try:
        texts = [lbl.text() for lbl in dlg3.findChildren(QLabel)]
        assert any("Elevation" in t and "works" in t for t in texts)
    finally:
        dlg3.deleteLater()


def test_hardware_dialog_shows_gpu_driver_and_vram(qapp):
    """The Hardware Info dialog renders driver, VRAM used/total, clock and
    temperature for each GPU."""
    from PySide6.QtWidgets import QLabel
    from src.ui.hardware_dialog import HardwareDialog

    info = {
        "cpu": {"name": "Test CPU", "cores": 8, "threads": 16},
        "gpus": [{
            "name": "NVIDIA GeForce RTX 4090",
            "memory": "24564 MiB",
            "vendor": "NVIDIA",
            "driver": "560.94",
            "memory_used": "3144 MiB",
            "core_clock": "2520 MHz",
            "temperature": "68 °C",
        }],
        "recommended_device": "NVIDIA GPU",
        "os": "Windows 11 (10.0.26100)",
        "machine": "AMD64",
        "python": {"version": "3.11.15", "executable": r"C:\venv\python.exe", "bits": 64},
    }
    dlg = HardwareDialog(info)
    try:
        texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        assert any("NVIDIA GeForce RTX 4090" in t and "NVIDIA" in t for t in texts)
        assert any("VRAM: 3144 MiB / 24564 MiB" in t for t in texts)
        assert any("Driver: 560.94" in t for t in texts)
        assert any("Núcleo (max): 2520 MHz" in t for t in texts)
        assert any("Temperatura: 68 °C" in t for t in texts)
    finally:
        dlg.deleteLater()


def test_detect_gpus_windows_parses_nvidia_smi_metrics(monkeypatch):
    """_detect_gpus_windows must parse driver, VRAM used, clock and
    temperature from the nvidia-smi CSV."""
    import src.hardware.detector as hw

    smi_csv = (
        "NVIDIA GeForce RTX 4090, 560.94, 24564, 3144, 2520, 68\r\n"
        "NVIDIA GeForce GTX 1080, 560.94, 8192, 1024, 1733, 55\r\n"
    )

    def fake_run_cmd(cmd):
        if "nvidia-smi" in cmd:
            return smi_csv
        return ""  # PowerShell/wmic no aportan nada

    monkeypatch.setattr(hw, "_run_cmd", fake_run_cmd)
    gpus = hw._detect_gpus_windows()
    assert len(gpus) == 2
    g0 = gpus[0]
    assert g0["driver"] == "560.94"
    assert g0["memory"] == "24564 MiB"
    assert g0["memory_used"] == "3144 MiB"
    assert g0["core_clock"] == "2520 MHz"
    assert g0["temperature"] == "68 °C"


def test_parse_video_controller_csv_includes_driver(monkeypatch):
    """The Win32_VideoController fallback keeps the driver version."""
    import src.hardware.detector as hw

    csv_out = (
        '"Name","AdapterRAM","VideoProcessor","AdapterCompatibility",'
        '"DriverVersion","Status"\r\n'
        '"AMD Radeon RX 6700 XT","12884901888","","Advanced Micro Devices, Inc.",'
        '"31.0.14033.1010","OK"\r\n'
    )
    gpus = hw._parse_video_controller_csv(csv_out)
    assert len(gpus) == 1
    assert gpus[0]["driver"] == "31.0.14033.1010"
    assert gpus[0]["vendor"] == "AMD"
    assert gpus[0]["memory"] == "12.0 GB"


@pytest.fixture()
def isolated_user_models(tmp_path, monkeypatch, isolated_engines_state):
    """Empuja user_models.json a temp y arranca limpio (con engines_state
    ya aislado por ``isolated_engines_state``)."""
    import src.ai.user_models as um
    monkeypatch.setattr(um, "get_session_dir", lambda: str(tmp_path))
    yield tmp_path
    um._LOAD_CACHE.clear()


# ==--------------------------------------------------------------------==
# 2bis. Registro dinámico de motores de usuario (Hub)
# ==--------------------------------------------------------------------==

def test_user_models_register_get_unregister(isolated_user_models):
    from src.ai.user_models import (all_models, catalog_entries, get_model,
                                    register, unregister)

    eid = "user-upscale-foo-bar-aaaa0000"
    assert register(eid, display_name="My SR", category="Upscale",
                    hf_repo_id="foo/bar", weight_file="model.pth") is True
    rec = get_model(eid)
    assert rec["display_name"] == "My SR"
    assert rec["category"] == "Upscale"
    assert rec["weight_file"] == "model.pth"

    entries = catalog_entries()
    mine = [e for e in entries if e["engine_id"] == eid][0]
    # Misma forma que el catálogo (el pipeline/nodos la consumen igual).
    for k in ("engine_id", "display_name", "category", "hf_repo_id", "hf_url",
              "sample_shape", "license", "is_implemented", "sentinel"):
        assert k in mine, k
    assert mine["hf_repo_id"] == "foo/bar"
    assert mine["sentinel"] == "model.pth"
    assert mine["is_user"] is True

    assert unregister(eid) is True
    assert get_model(eid) is None
    assert eid not in all_models()


def test_user_models_register_rejects_bad_slug(isolated_user_models):
    from src.ai.user_models import register, all_models
    assert register("../evil", display_name="x") is False
    assert register("User MixedCase", display_name="x") is False
    assert all_models() == {}


def test_registry_fusion_list_installed_and_get_entry(isolated_user_models):
    from src.ai.user_models import register
    from src.ai.engines_state import mark_installed, get_state
    from src.ai.registry import get_entry, get_engine_meta, get_engine_dir, list_installed
    from src.ai.hf_search import user_engine_id
    import os

    eid = user_engine_id("Upscale", "bdsr/4x-UltraSharp")
    register(eid, display_name="4x UltraSharp", category="Upscale",
             hf_repo_id="bdsr/4x-UltraSharp", weight_file="model.pth", scale=4)

    # Sin pesos en disco aún no cuenta como instalado.
    assert eid not in {e["engine_id"] for e in list_installed("Upscale")}

    target = get_engine_dir(eid)
    os.makedirs(os.path.join(target, "weights"), exist_ok=True)
    open(os.path.join(target, "weights", "4x-UltraSharp.pth"), "w").close()
    mark_installed(eid, install_path=target)

    ids = {e["engine_id"] for e in list_installed("Upscale")}
    assert eid in ids

    entry = get_engine_meta(eid)
    assert entry is not None
    assert entry["display_name"] == "4x UltraSharp"
    assert get_state(eid)["installed"] is True

    # Motores de usuario siguen el layout de catálogo: models/<categoria>/...
    assert target == os.path.join(
        str(isolated_user_models), "models", "upscale",
        "bdsr-4x-ultrasharp-" + eid.rsplit("-", 1)[1])


def test_registry_fusion_get_entry_and_scale(isolated_user_models):
    from src.ai.user_models import register
    from src.ai.registry import get_entry, get_scale_factor

    eid = "user-upscale-foo-mymodel-12345678"
    register(eid, display_name="MyModel", category="Upscale",
             hf_repo_id="foo/mymodel", weight_file="m.pth", scale=3)

    entry = get_entry(eid)
    assert entry is not None
    assert entry["is_user"] is True
    assert get_scale_factor(eid) == 3  # leido de sample_shape dinámico

    # Id de catálogo sigue resolviendo igual.
    assert get_entry("upscale-omnisr-x4") is not None
    # Id desconocido -> None.
    assert get_entry("no-existe-123") is None


def test_registry_categories_include_user_categories(isolated_user_models):
    from src.ai.user_models import register
    from src.ai.registry import categories

    before = categories()
    register("user-x9-colorize-myc-99999999", display_name="My Color",
             category="Colorize", hf_repo_id="x9/myc")
    after = categories()
    assert "Colorize" in after
    # categorías ya presentes no se duplican
    assert after.count("Colorize") == 1


def test_all_states_includes_user_engines(isolated_user_models):
    from src.ai.user_models import register
    from src.ai.engines_state import all_states

    register("user-x9-cat-one-00000000", display_name="One", category="Upscale",
             hf_repo_id="x/one")
    states = all_states()
    assert "user-x9-cat-one-00000000" in states


# ==--------------------------------------------------------------------==
# 9. Hub search (HuggingFace libre) + user engine ids
# ==--------------------------------------------------------------------==


class _FakeRepoFile:
    """``RepoFile``-like object with only ``rfilename``."""

    def __init__(self, rfilename):
        self.rfilename = rfilename


class _FakeModelInfo:
    """``ModelInfo``-like object with the attributes ``search_hub_models`` reads."""

    def __init__(self, model_id, files, tags=(), pipeline_tag=None,
                 library_name=None, downloads=0, likes=0, license=None):
        self.modelId = model_id
        self.id = model_id
        self.downloads = downloads
        self.likes = likes
        self.tags = list(tags)
        self.pipeline_tag = pipeline_tag
        self.library_name = library_name
        self.lastModified = None
        self.siblings = [_FakeRepoFile(f) for f in files]
        self.cardData = type("Card", (), {"license": license})()


class _FakeHfApi:
    """Sustituye ``HfApi`` y registra las llamadas (kwargs) para asserts
    de cache y paginación cliente (``list_models`` 1.x ya no acepta
    ``offset``: la paginación se hace con islice sobre el iterable)."""

    calls: list[dict] = []

    def __init__(self, token=None):
        self.token = token

    def list_models(self, **kwargs):
        _FakeHfApi.calls.append(dict(kwargs))
        # ``islice`` pagina sobre este iterable: no hay offset server-side.
        return [
            _FakeModelInfo(
                "owner/4x-UltraSharp",
                files=["model.pth", "README.md"],
                tags=["image-to-image", "super-resolution"],
                pipeline_tag="image-to-image",
                downloads=42_000,
                license="mit",
            ),
            _FakeModelInfo(
                "owner/rife-v4.6",
                files=["flownet.pkl", "README.md"],
                pipeline_tag=None,
                downloads=8_000,
            ),
            _FakeModelInfo(
                "owner/film-vfi",
                files=["flownet.pth", "README.md"],
                pipeline_tag=None,
                downloads=15_000,
            ),
            _FakeModelInfo(
                "bigcorp/llm-7b",
                files=["pytorch_model.bin", "config.json"],
                tags=["text-generation"],
                pipeline_tag="text-generation",
                downloads=999_999,
            ),
            _FakeModelInfo(
                "mystery/random-weights",
                files=["model.safetensors", "README.md"],
                tags=["image-to-image"],
                pipeline_tag="image-to-image",
                downloads=500,
            ),
        ]


def test_user_engine_id_is_slug_safe_and_deterministic():
    from src.ai.hf_search import user_engine_id
    from src.ai.registry import _SLUG_RE

    eid = user_engine_id("Upscale", "ai-forever/Real-ESRGAN")
    assert _SLUG_RE.match(eid), eid
    assert eid.startswith("user-upscale-")
    assert eid == user_engine_id("Upscale", "ai-forever/Real-ESRGAN")
    assert eid != user_engine_id("Upscale", "ai-forever/Real-ESRGan")
    assert user_engine_id("FaceRestore", "sczhou/CodeFormer").startswith("user-facerestore-")
    assert user_engine_id("Upscale", "") != ""


def test_detect_category_heuristics():
    from src.ai.hf_search import _detect_category

    cases = [
        (("bdsr/4x-UltraSharp", ["image-to-image"], "image-to-image"), "Upscale"),
        (("owner/Real-ESRGAN", [], None), "Upscale"),
        (("owner/rife-v4.6", [], None), "Interpolate"),
        (("owner/frame-interpolation", [], None), "Interpolate"),
        (("owner/DeOldify", [], None), "Colorize"),
        (("owner/NAFNet-denoise", [], None), "Denoise"),
        (("owner/GFPGAN", [], None), "FaceRestore"),
        (("owner/codeformer", [], None), "FaceRestore"),
        (("owner/llm-7b", ["text-generation"], "text-generation"), None),
        (("owner/random", [], None), None),
    ]
    for (repo, tags, pipe), expected in cases:
        assert _detect_category(repo, tags, pipe) == expected, repo


def test_search_hub_models_filters_and_shapes(monkeypatch):
    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    from src.ai.hf_search import search_hub_models

    results = search_hub_models(category="Upscale", use_cache=False)
    ids = {r["hf_repo_id"] for r in results}

    # El repo SR de verdad entra con confianza de categoría.
    assert "owner/4x-UltraSharp" in ids
    sr = next(r for r in results if r["hf_repo_id"] == "owner/4x-UltraSharp")
    assert sr["category_confidence"] is True
    assert sr["is_user"] is True
    assert sr["engine_id"].startswith("user-upscale-")
    assert sr["downloads"] == 42_000
    assert sr["license"] == "mit"
    assert "model.pth" in sr["files"]

    # RIFE es de otra categoría -> excluido del tab Upscale.
    assert "owner/rife-v4.6" not in ids
    # LLM con .bin pero sin señal de imagen -> excluido.
    assert "bigcorp/llm-7b" not in ids
    # Repo sin categoría pero con señal de imagen -> entra "incierto".
    assert "mystery/random-weights" in ids
    unc = next(r for r in results if r["hf_repo_id"] == "mystery/random-weights")
    assert unc["category_confidence"] is False
    assert unc["detected_category"] is None


def test_search_hub_models_engine_compat_filter(monkeypatch):
    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    from src.ai.hf_search import search_hub_models

    # engine_id=torch: solo repos con pesos torch (pth/safetensors/bin).
    results = search_hub_models(category="Upscale", engine_id="torch", use_cache=False)
    ids = {r["hf_repo_id"] for r in results}
    assert "owner/4x-UltraSharp" in ids  # .pth -> torch OK
    assert "mystery/random-weights" in ids  # .safetensors -> torch OK


def test_search_hub_models_cache_no_offset_kwargs(monkeypatch):
    """La API nueva de huggingface_hub (1.x) no acepta ``offset``: la
    llamada a ``list_models`` no debe llevar ni ``offset`` ni ``limit``
    server-side (la paginación se hace en cliente con islice)."""
    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    _FakeHfApi.calls.clear()
    from src.ai.hf_search import search_hub_models, clear_cache

    r1 = search_hub_models(category="Upscale", use_cache=True)
    r2 = search_hub_models(category="Upscale", use_cache=True)
    assert len(_FakeHfApi.calls) == 1  # segunda llamada servida del cache

    search_hub_models(category="Upscale", page=1, limit=30, use_cache=True)
    call = _FakeHfApi.calls[-1]
    assert call.get("sort") == "downloads"
    assert "-downloads" not in call.get("sort", "")
    assert "offset" not in call
    assert "limit" not in call

    clear_cache()
    search_hub_models(category="Upscale", use_cache=True)
    assert len(_FakeHfApi.calls) == 3  # tras clear_cache vuelve a llamar


def test_search_hub_models_paginates_client_side(monkeypatch):
    """Página 0/1/2 (limit=2) devuelven slices disjuntos del iterable de
    ``list_models``: la paginación funciona sin el parámetro ``offset``."""
    class _PagedApi:
        calls: list[dict] = []

        def __init__(self, token=None):
            pass

        def list_models(self, **kwargs):
            _PagedApi.calls.append(dict(kwargs))
            return [
                _FakeModelInfo("owner/4x-UltraSharp", files=["model.pth"],
                               tags=["image-to-image"], pipeline_tag="image-to-image"),
                _FakeModelInfo("owner/rife-v4.6", files=["flownet.pkl", "model.pth"]),
                _FakeModelInfo("owner/film-vfi", files=["flownet.pth"]),
                _FakeModelInfo("bigcorp/llm-7b", files=["pytorch_model.bin"],
                               tags=["text-generation"], pipeline_tag="text-generation"),
                _FakeModelInfo("mystery/random-weights", files=["model.safetensors"],
                               tags=["image-to-image"], pipeline_tag="image-to-image"),
            ]

    monkeypatch.setattr("huggingface_hub.HfApi", _PagedApi)
    _PagedApi.calls.clear()
    from src.ai.hf_search import search_hub_models

    # category=None: entran todos los repos con categoría detectada o señal.
    p0 = {r["hf_repo_id"] for r in search_hub_models(category=None, page=0, limit=2, use_cache=False)}
    p1 = {r["hf_repo_id"] for r in search_hub_models(category=None, page=1, limit=2, use_cache=False)}
    p2 = {r["hf_repo_id"] for r in search_hub_models(category=None, page=2, limit=2, use_cache=False)}

    assert p0 == {"owner/4x-UltraSharp", "owner/rife-v4.6"}
    assert p1 == {"owner/film-vfi"}
    assert p2 == {"mystery/random-weights"}
    # Sin solapes ni saltos entre páginas de distinto tamaño.
    assert p0.isdisjoint(p1) and p1.isdisjoint(p2)
    # El filtrado de categoría sigue aplicándose tras el slice.
    assert "bigcorp/llm-7b" not in p0 | p1 | p2


def test_search_hub_models_category_none_any_category(monkeypatch):
    """category=None (pestaña "All categories") no descarta los repos con
    categoría detectada; solo quedan fuera los sin categoría Y sin señal."""
    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    from src.ai.hf_search import search_hub_models

    results = search_hub_models(category=None, use_cache=False)
    ids = {r["hf_repo_id"] for r in results}
    assert "owner/4x-UltraSharp" in ids      # Upscale detectado
    assert "owner/film-vfi" in ids           # Interpolate detectado (sin filtro)
    assert "mystery/random-weights" in ids   # incierto con señal de imagen
    assert "bigcorp/llm-7b" not in ids       # LLM sin señal -> fuera
    rife = next(r for r in results if r["hf_repo_id"] == "owner/film-vfi")
    assert rife["category"] == "Interpolate"


def test_detect_model_arch_and_scale():
    from src.ai.architectures import detect_model_arch_and_scale

    class _S:
        def __init__(self, *shape):
            self.shape = shape

    # RRDBNet x4 (Real-ESRGAN): dos conv_up -> scale 4
    rrdb = {
        "conv_first.weight": _S(64, 3, 3, 3),
        "body.0.rdb1.conv1.weight": _S(32, 64, 3, 3),
        "conv_up1.weight": _S(256, 64, 3, 3),
        "conv_up2.weight": _S(256, 64, 3, 3),
        "conv_last.weight": _S(3, 64, 3, 3),
    }
    assert detect_model_arch_and_scale(rrdb) == ("rrdb", 4)

    # SRVGGNetCompact x4 (AnimeVideo): última conv 3*4*4=48 canales
    srvgg = {
        "body.0.weight": _S(64, 3, 3, 3),
        "body.1.weight": _S(64,),
        "body.32.weight": _S(48, 64, 3, 3),
        "body.33.weight": _S(64,),
    }
    assert detect_model_arch_and_scale(srvgg) == ("srvgg", 4)

    # OmniSR x4
    omnisr = {
        "input.weight": _S(64, 3, 3, 3),
        "output.weight": _S(64, 64, 3, 3),
        "residual_layer.0.residual_layer.0.layer.0.fn.0.weight": _S(64, 64, 1, 1),
        "up.0.weight": _S(48, 64, 3, 3),
    }
    assert detect_model_arch_and_scale(omnisr) == ("omnisr", 4)

    # CUGAN x4
    cugan = {
        "unet1.conv1.conv.0.weight": _S(32, 3, 3, 3),
        "conv_final.weight": _S(48, 32, 3, 3),
    }
    assert detect_model_arch_and_scale(cugan) == ("cugan", 4)

    # Desconocidos / inválidos
    assert detect_model_arch_and_scale({"foo": 1}) is None
    assert detect_model_arch_and_scale(None) is None

    # Checkpoints envueltos (params_ema) se desempaquetan
    wrapped = {"params_ema": dict(rrdb)}
    assert detect_model_arch_and_scale(wrapped) == ("rrdb", 4)


def test_detect_arch_and_scale_file_missing_and_unknown():
    from src.ai.architectures import detect_arch_and_scale

    assert detect_arch_and_scale("") == (None, None)
    assert detect_arch_and_scale("Z:/no/such/file.pth") == (None, None)

    # Archivo real pero no es un state_dict -> (None, None) sin excepción.
    p = os.path.join(tempfile.gettempdir(), "draggy_dummy_weights.bin")
    with open(p, "wb") as f:
        f.write(b"not a weight file at all")
    try:
        assert detect_arch_and_scale(p) == (None, None)
    finally:
        os.remove(p)


# ==--------------------------------------------------------------------==
# 7. AI chain: split, scale, end-to-end ordering
# ==--------------------------------------------------------------------==


class _FakeEngine:
    """Minimal AIInferenceEngine stand-in for pure pipeline tests."""

    def __init__(self, engine_id, scale=1, mode="upscale"):
        self.engine_id = engine_id
        self._scale = scale
        self._mode = mode
        self._failed = False
        self.order_log = []

    def get_scale_factor(self):
        return self._scale

    def process_frame(self, frame):
        self.order_log.append(self.engine_id)
        if self._failed:
            raise RuntimeError(f"{self.engine_id} boom")
        if self._scale > 1:
            import numpy as _np
            return _np.repeat(_np.repeat(frame, self._scale, axis=0), self._scale, axis=1)
        return frame

    def interpolate_frame(self, prev, cur):
        self.order_log.append(f"{self.engine_id}:interp")
        return cur


def test_split_ai_chain_no_interp_preserves_order():
    from src.processing.pipeline import _split_ai_chain

    ups = _FakeEngine("upscale", 2)
    den = _FakeEngine("denoise", 1)
    col = _FakeEngine("colorize", 1)
    antes, despues, interp = _split_ai_chain([ups, den, col])
    assert interp is None
    assert [e.engine_id for e in antes] == ["upscale", "denoise", "colorize"]
    assert despues == []


def test_split_ai_chain_interp_in_middle():
    from src.processing.pipeline import _split_ai_chain

    ups = _FakeEngine("upscale", 2)
    interp = _FakeEngine("interp", 1, mode="interpolate")
    den = _FakeEngine("denoise", 1)
    antes, despues, interp_step = _split_ai_chain([ups, interp, den])
    assert interp_step is interp
    assert [e.engine_id for e in antes] == ["upscale"]
    assert [e.engine_id for e in despues] == ["denoise"]


def test_split_ai_chain_only_first_interp_honored():
    from src.processing.pipeline import _split_ai_chain

    i1 = _FakeEngine("interp1", 1, mode="interpolate")
    i2 = _FakeEngine("interp2", 1, mode="interpolate")
    antes, despues, interp_step = _split_ai_chain([i1, i2])
    assert interp_step is i1
    assert [e.engine_id for e in despues] == ["interp2"]


def test_compute_total_scale_chain_product():
    from src.processing.pipeline import _compute_total_scale

    assert _compute_total_scale([_FakeEngine("a", 2), _FakeEngine("b", 4)]) == 8
    assert _compute_total_scale([_FakeEngine("a", 2), _FakeEngine("b", 1)]) == 2
    # Interp-only engines do not change resolution -> excluded.
    assert _compute_total_scale([
        _FakeEngine("a", 2),
        _FakeEngine("i", 4, mode="interpolate"),
    ]) == 2
    assert _compute_total_scale([_FakeEngine("den", 1)]) == 1
    assert _compute_total_scale([]) == 1


def test_generate_preview_runs_the_real_ai_chain(nvenc_clip):
    """AI preview must execute the selected chain, not only FFmpeg encode."""
    from src.processing.pipeline import generate_preview

    ffmpeg, src, tmp = nvenc_clip
    engine = _FakeEngine("preview-engine", 1)
    original, processed, artifacts = generate_preview(
        ffmpeg,
        src,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "800",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=[engine],
    )
    assert original.startswith(b"\xff\xd8")
    assert processed.startswith(b"\xff\xd8")
    assert engine.order_log, "the preview never called the AI engine"
    # The AI preview renders ONE frame: the old path ran the whole 5 s window
    # (125 frames at 25 fps) only to display a still.
    assert len(engine.order_log) == 1, engine.order_log
    assert artifacts["single_frame"] is True
    assert artifacts["clip_length"] <= 0.2
    assert os.path.isfile(artifacts["compressed_clip"])
    assert artifacts["source"] == src
    assert artifacts["duration"] > 0
    assert 0 <= artifacts["time"] <= artifacts["duration"]
    shutil.rmtree(artifacts["dir"], ignore_errors=True)


def test_preview_dialog_ai_single_frame_hides_the_frame_slider(qapp, tmp_path):
    """A one-frame AI preview must not offer a 5 s scrubber it cannot fill."""
    from PySide6.QtGui import QPixmap
    from src.ui.preview_dialog import PreviewDialog

    pixmap = QPixmap(64, 36)
    pixmap.fill()
    artifacts = {
        "dir": str(tmp_path),
        "compressed_clip": str(tmp_path / "clip.mp4"),
        "clip_start": 12.0,
        "clip_length": 0.1,
        "duration": 600.0,
        "time": 12.0,
        "single_frame": True,
    }
    dialog = PreviewDialog(pixmap, pixmap, "", artifacts=artifacts)
    try:
        assert not hasattr(dialog, "frame_slider")
    finally:
        dialog.close()


def test_preview_dialog_frame_slider_is_limited_to_the_clip(qapp, tmp_path):
    """The scrubber covers the encoded 5 s clip, not the whole source video.

    Before, it ranged over the full source duration and asking for minute 10
    showed the last frame of a 5 s clip next to the original at minute 10.
    """
    from PySide6.QtGui import QPixmap
    from src.ui.preview_dialog import PreviewDialog

    pixmap = QPixmap(64, 36)
    pixmap.fill()
    artifacts = {
        "dir": str(tmp_path),
        "compressed_clip": str(tmp_path / "clip.mp4"),
        "clip_start": 10.0,
        "clip_length": 5.0,
        "duration": 600.0,
        "time": 12.5,
        "single_frame": False,
    }
    dialog = PreviewDialog(pixmap, pixmap, "", artifacts=artifacts)
    try:
        assert dialog.frame_slider.maximum() == 50
        assert dialog.frame_slider.value() == 25
    finally:
        dialog.close()


def test_generate_preview_honors_preview_time(nvenc_clip):
    """preview_time centra el clip y extrae EXACTAMENTE ese frame en vez
    del frame aleatorio por defecto."""
    from src.processing.pipeline import generate_preview

    ffmpeg, src, tmp = nvenc_clip
    target = 0.7  # dentro del clip de 1 s
    original, processed, artifacts = generate_preview(
        ffmpeg,
        src,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "800",
            "pixel_format": "yuv420p",
            "resolution": "original",
            "preview_time": target,
        },
    )
    assert original.startswith(b"\xff\xd8")
    assert processed.startswith(b"\xff\xd8")
    # El instante comparado es el pedido, no un frame aleatorio.
    assert abs(artifacts["time"] - target) < 0.2
    # La preview sin IA conserva el clip de 5 s y su selector.
    assert artifacts["single_frame"] is False
    assert abs((artifacts["clip_start"] + artifacts["clip_length"] / 2) - target) < 1.0
    shutil.rmtree(artifacts["dir"], ignore_errors=True)


def test_cleanup_preview_artifacts_removes_dir(tmp_path):
    """_cleanup_preview_artifacts elimina el directorio de artefactos tras
    cerrar el diálogo; tolerante a None y a directorios inexistentes."""
    from src.ui.main_window import _cleanup_preview_artifacts

    d = tmp_path / "artifacts"
    d.mkdir()
    (d / "clip.mp4").write_bytes(b"x")
    artifacts = {"dir": str(d), "compressed_clip": str(d / "clip.mp4")}
    _cleanup_preview_artifacts(artifacts)
    assert not d.exists()

    _cleanup_preview_artifacts(None)
    _cleanup_preview_artifacts({"dir": str(tmp_path / "nope")})


def test_preview_time_field_parsed_into_settings(qapp, monkeypatch):
    """El campo 'Frame at' de la barra inferior se parsea a segundos en
    settings['preview_time']; un valor inválido no bloquea el preview."""
    from PySide6.QtWidgets import QLineEdit
    from src.ui.main_window import MainWindow

    mw = MainWindow.__new__(MainWindow)
    _ui_button_stub(mw)
    mw.input_path = "/tmp/video.mp4"
    mw.worker = None
    mw.preview_worker = None
    mw._maybe_ffmpeg_health_check = lambda: True
    mw._remember_runtime_prefs = lambda s: None
    launched = []
    mw._run_preview_worker = (
        lambda settings, ai_engines=None: launched.append(settings)
    )
    messages = []
    mw._on_status_message = messages.append

    class _SettingsPanel:
        def get_settings(self):
            return {"codec": "h264_nvenc"}

    class _Workflow:
        def get_pipeline(self):
            return ["Import", "Compress"]

        def get_selected_engines(self):
            return {}

    mw.settings_panel = _SettingsPanel()
    mw.workflow = _Workflow()
    monkeypatch.setattr("src.ui.main_window.persist_last_job", lambda **k: None)

    # Valor válido HH:MM:SS -> 90 segundos.
    mw.preview_time_edit = QLineEdit("00:01:30")
    mw._preview()
    assert launched, "el preview debería haberse lanzado"
    assert launched[0].get("preview_time") == 90.0

    # Vacío -> sin preview_time (comportamiento aleatorio por defecto).
    launched.clear()
    mw.preview_time_edit = QLineEdit("")
    mw._preview()
    assert "preview_time" not in launched[0]

    # Valor inválido -> se ignora con aviso, no bloquea.
    launched.clear()
    mw.preview_time_edit = QLineEdit("not-a-time")
    mw._preview()
    assert launched
    assert "preview_time" not in launched[0]
    assert messages and "ignored" in messages[-1]


def test_compress_video_with_ai_chain_order_and_scale(nvenc_clip):
    """Chain of two engines must run in order and output the total scale."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain4.mp4")
    engines = [_FakeEngine("first-2x", 2), _FakeEngine("second-2x", 2)]
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=engines,
    )
    assert ok is True
    assert os.path.exists(dst) and os.path.getsize(dst) > 0
    # Both engines ran, in chain order, and the first frame went through
    # the whole chain before the second one.
    assert engines[0].order_log
    assert engines[1].order_log
    assert engines[0].order_log[0] == "first-2x"
    assert engines[1].order_log[0] == "second-2x"
    # Interleaved: first-2x, second-2x, first-2x, second-2x, ...
    assert engines[0].order_log[:2] == ["first-2x", "first-2x"]
    assert engines[1].order_log[:2] == ["second-2x", "second-2x"]


def test_compress_video_with_ai_chain_engine_failure_degrades(nvenc_clip):
    """A failing engine is disabled mid-render; the chain still completes."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_fail.mp4")
    bad = _FakeEngine("boom-engine", 1)
    bad._failed = True  # fail on every frame from frame 0
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=[_FakeEngine("ok-engine", 1), bad],
    )
    assert ok is True
    assert os.path.exists(dst) and os.path.getsize(dst) > 0
    assert bad._failed is True


def test_compress_video_with_ai_interp_writes_double_frames(nvenc_clip):
    """Interp step doubles the output frame count (interp + current)."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_interp.mp4")
    interp_engine = _FakeEngine("interp-step", 1, mode="interpolate")
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=[interp_engine],
    )
    assert ok is True
    assert os.path.exists(dst) and os.path.getsize(dst) > 0
    # First frame has no interp; every subsequent one emits interp+current.
    assert "interp-step:interp" in interp_engine.order_log


def test_compress_video_with_ai_native_uses_model_size(nvenc_clip):
    """'Model native' (settings ai_native) must size the encoder to the
    REAL output of the chain — a 2x-scaling fake chain fed a 640x360 clip
    therefore encodes at 1280x720, NOT at the computed scale reduction."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_native.mp4")
    model = _FakeEngine("native-model", 2)
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
            # The ui picked 'Model native': the encoder must use the model's
            # own output resolution instead of ai_scale/chain product.
            "ai_native": True,
            "ai_scale": 1,
        },
        inference_engines=[model],
    )
    assert ok is True
    assert os.path.exists(dst) and os.path.getsize(dst) > 0

    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe.exe")
    assert os.path.exists(ffprobe)
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height",
         "-of", "default=noprint_wrappers=1", dst],
        capture_output=True, text=True, timeout=30,
    ).stdout
    fields = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            fields[k.strip()] = v.strip()
    # 640x360 -> _FakeEngine(scale=2) -> 1280x720 (the model's real output).
    assert fields.get("width") == "1280", fields
    assert fields.get("height") == "720", fields


def test_compress_video_with_ai_native_probe_fallback(nvenc_clip):
    """If the native probe fails (engine error on the probe frame), the
    render falls back to the computed scaled resolution instead of dying."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_native_fallback.mp4")

    class _ExplodingProbe(_FakeEngine):
        def process_frame(self, frame):
            # First call is the probe; subsequent calls are real frames.
            if not getattr(self, "_probe_done", False):
                self._probe_done = True
                raise RuntimeError("probe boom")
            return super().process_frame(frame)

    engine = _ExplodingProbe("native-fallback", 2)
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
            "ai_native": True,
            "ai_scale": 2,
        },
        inference_engines=[engine],
    )
    assert ok is True
    assert os.path.exists(dst) and os.path.getsize(dst) > 0
    # Fallback path still wrote frames (chain completed).
    assert engine.order_log


def test_audio_mux_args_copy_passthrough_without_boost():
    """-c:a copy when boost is off (no re-encode, fastest path)."""
    from src.processing.pipeline import _audio_mux_args

    assert _audio_mux_args("copy", None, False) == ["-c:a", "copy"]


def test_audio_mux_args_boost_uses_two_pass_loudnorm():
    """Boost + measured loudness → re-encode AAC with linear loudnorm."""
    from src.processing.pipeline import _audio_mux_args

    meas = {
        "input_i": "-18.5", "input_tp": "-1.1", "input_lra": "9.2",
        "input_thresh": "-28.0", "target_offset": "0.4",
    }
    args = _audio_mux_args("copy", meas, True)
    assert args[0:4] == ["-c:a", "aac", "-b:a", "192k"]
    af = args[args.index("-af") + 1]
    assert "loudnorm=I=-16:TP=-1.5:LRA=11" in af
    assert "measured_I=-18.5000" in af
    assert "linear=true" in af


def test_audio_mux_args_boost_fallback_single_pass():
    """Boost without measured levels → single-pass loudnorm defaults."""
    from src.processing.pipeline import _audio_mux_args

    args = _audio_mux_args("copy", None, True)
    assert args[0:4] == ["-c:a", "aac", "-b:a", "192k"]
    af = args[args.index("-af") + 1]
    assert af == "loudnorm=I=-16:TP=-1.5:LRA=11"


def test_audio_mux_args_mp3_keeps_libmp3lame():
    """boost + audio=mp3 keeps the LAME encoder."""
    from src.processing.pipeline import _audio_mux_args

    args = _audio_mux_args("mp3", None, True)
    assert args[0] == "-c:a" and args[1] == "libmp3lame"


def test_audio_mux_args_webm_uses_libopus():
    """WebM container forces libopus (AAC/MP3 are invalid in WebM)."""
    from src.processing.pipeline import _audio_mux_args

    args = _audio_mux_args("copy", None, True, container_format="webm")
    assert args[0:2] == ["-c:a", "libopus"]
    assert "aac" not in args[:4]


def test_compress_video_with_ai_audio_boost_keeps_audio(nvenc_clip):
    """Audio Boost in the AI chain must re-encode audio and keep a track."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_boost.mp4")
    status_lines = []
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "copy",
            "audio_boost": True,
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=[_FakeEngine("upscale-2x", 2)],
        status_callback=status_lines.append,
    )
    assert ok is True
    assert os.path.exists(dst) and os.path.getsize(dst) > 0
    # Audio Boost must run the loudness measurement pass on the source.
    assert any("Analyzing audio levels" in line for line in status_lines), status_lines

    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe.exe")
    assert os.path.exists(ffprobe), "ffprobe not shipped with full build"
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name",
         "-of", "default=noprint_wrappers=1", dst],
        capture_output=True, text=True, timeout=30,
    ).stdout
    # Boost re-encodes to AAC, not a raw copy of the source track.
    assert "aac" in out, f"expected re-encoded AAC audio, got: {out!r}"
    # No leftover parallel-audio temp files must survive the mux cleanup.
    leftovers = [f for f in os.listdir(tmp) if f.startswith(".drag-audio-")]
    assert leftovers == [], leftovers


def test_ai_chain_emits_phase_order(nvenc_clip):
    """compress_video_with_ai must emit probe -> engine -> measure -> audio -> mux."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_phases.mp4")
    events = []

    def cb(ev):
        events.append(ev)

    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "copy",
            "audio_boost": True,
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=[_FakeEngine("upscale-2x", 2)],
        phase_cb=cb,
    )
    assert ok is True
    starts = [e for e in events if e["ev"] == "start"]
    ids = [e["id"] for e in starts]
    assert ids[0] == "probe", ids
    assert any(i.startswith("engine-") for i in ids), ids
    assert "measure" in ids, ids  # boost adds a loudness-measure phase
    assert "audio" in ids, ids
    assert "mux" in ids, ids
    assert ids.index("probe") < ids.index("measure") < ids.index("audio") < ids.index("mux")
    # Every phase that started also ended (or failed).
    for ph in ids:
        ended = [e["id"] for e in events if e["ev"] in ("end", "failed")]
        assert ph in ended, (ph, events)


def test_ai_chain_mux_phase_completes_when_no_audio(nvenc_clip):
    """Chain without audio still emits mux completion (no crash)."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_noaudio.mp4")
    events = []
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "noaudio",
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=[_FakeEngine("upscale-2x", 2)],
        phase_cb=events.append,
    )
    assert ok is True
    ended_ids = [e["id"] for e in events if e["ev"] in ("end", "failed")]
    # Finalization phase always runs (encoder finalize); audio phase does not.
    assert "mux" in ended_ids
    assert "audio" not in ended_ids
    assert "measure" not in ended_ids
    assert any(i.startswith("engine-") for i in ended_ids)
    assert "probe" in ended_ids
    assert not [f for f in os.listdir(tmp) if f.startswith(".drag-audio-")]


def test_parallel_audio_no_boost_skips_thread(nvenc_clip):
    """copy + no boost keeps the fast passthrough (no parallel encode)."""
    from src.processing.pipeline import compress_video_with_ai

    ffmpeg, src, tmp = nvenc_clip
    dst = os.path.join(tmp, "chain_copy.mp4")
    events = []
    ok = compress_video_with_ai(
        ffmpeg,
        src,
        dst,
        {
            "audio": "copy",
            "audio_boost": False,
            "format": "mp4",
            "codec": "h264_nvenc",
            "preset": "p5",
            "bitrate": "1500",
            "pixel_format": "yuv420p",
            "resolution": "original",
        },
        inference_engines=[_FakeEngine("upscale-2x", 2)],
        phase_cb=events.append,
    )
    assert ok is True
    assert any(e["id"] == "mux" and e["ev"] == "end" for e in events)
    leftovers = [f for f in os.listdir(tmp) if f.startswith(".drag-audio-")]
    assert leftovers == []


def test_task_history_roundtrip_and_failsafe(tmp_path, monkeypatch):
    """start/update/finish/list round-trip; corrupted file degrades to []."""
    import src.task_history as th

    monkeypatch.setenv("DEBUG_TASK_HISTORY_DIR", str(tmp_path))
    # Point the module at the tmp session dir.
    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    assert th.start_task("t1", "video.mp4", input_path="C:\\in.mp4")
    assert th.update_phase("t1", "engine-1", "Upscale A", "running", 40)
    assert th.update_phase("t1", "mux", "Mux", "running", 10)
    assert th.finish_task("t1", "success")

    tasks = th.list_tasks()
    assert len(tasks) == 1
    t1 = tasks[0]
    assert t1["status"] == "success"
    phase_ids = {p["phase_id"] for p in t1["phases"]}
    assert phase_ids == {"engine-1", "mux"}
    assert th.get_task("t1")["name"] == "video.mp4"

    # Corrupt the file: listing must not raise.
    (tmp_path / "tasks.json").write_text("{not json", encoding="utf-8")
    assert th.list_tasks() == []
    assert th.get_task("nope") is None


def test_task_history_clear(tmp_path, monkeypatch):
    import src.task_history as th

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    th.start_task("x", "a.mp4")
    assert th.clear() is True
    assert th.list_tasks() == []


def test_tasks_panel_widget_smoke(qapp):
    """TasksPanel renders tasks/phases and toggles without crashing."""
    from src.ui.tasks_panel import TasksPanel

    panel = TasksPanel()
    panel.get_or_create("job-1", "movie.mp4")
    card = panel._cards["job-1"]
    card.set_running()
    card.update_phase_evt({"id": "engine-1", "label": "Upscale", "ev": "start", "pct": 0})
    card.update_phase_evt({"id": "engine-1", "ev": "progress", "pct": 50})
    card.update_phase_evt({"id": "mux", "label": "Mux", "ev": "start", "pct": 0})
    card.update_phase_evt({"id": "mux", "ev": "end", "pct": 100})
    panel.mark_finished("job-1", "success")
    assert card._status == "completed"
    assert "engine-1" in card._phases and "mux" in card._phases

    # History rebuild path must not crash either.
    panel.rebuild([
        {"task_id": "old-1", "name": "old.mp4", "status": "success",
         "phases": [{"phase_id": "engine-1", "label": "Upscale",
                     "status": "done", "pct": 100}]}
    ])
    assert "old-1" in panel._cards
    assert panel._cards["old-1"]._status == "completed"

    # Log tab: append + clear without crashing.
    panel.append_log("first line")
    panel.append_log("second line")
    assert panel.log_view.toPlainText().count("\n") >= 1
    panel._on_clear_log()
    assert panel.log_view.toPlainText() == ""


def test_tasks_panel_clear_all_removes_every_card(qapp):
    """clear_all() must wipe every visible card (fixes Clear history)."""
    from src.ui.tasks_panel import TasksPanel

    panel = TasksPanel()
    for i in range(3):
        panel.get_or_create(f"job-{i}", f"file-{i}.mp4")
    assert len(panel._cards) == 3
    assert len(panel._order) == 3

    panel.clear_all()
    assert panel._cards == {}
    assert panel._order == []
    assert panel._list_layout.count() == 1  # solo queda el stretch


def test_tasks_panel_rebuild_replaces_not_duplicates(qapp):
    """rebuild() substituye la lista: no duplica tarjetas antiguas."""
    from src.ui.tasks_panel import TasksPanel

    panel = TasksPanel()
    panel.rebuild([
        {"task_id": "a", "name": "a.mp4", "status": "success", "phases": []}
    ])
    assert "a" in panel._cards
    panel.rebuild([
        {"task_id": "b", "name": "b.mp4", "status": "running", "phases": []}
    ])
    assert "a" not in panel._cards
    assert "b" in panel._cards


# ---------------------------------------------------------------------------
# 13. Task queue: persistent render queue (video2x-style batching)
# ---------------------------------------------------------------------------


def test_task_queue_roundtrip_and_failsafe(tmp_path, monkeypatch):
    """enqueue/list/set_status/first_pending round-trip; corrupt file -> []."""
    import src.task_queue as tq

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid1 = tq.enqueue(
        name="a.mp4", input_path="C:\\in\\a.mp4",
        output_path="C:\\out\\a_comp.mp4",
        settings={"codec": "h264_nvenc", "bitrate": "1500"},
        ai_engines={"Upscale": "realesrgan-x4"},
        pipeline_order=["Upscale"],
    )
    assert qid1
    qid2 = tq.enqueue(
        name="b.mp4", input_path="C:\\in\\b.mp4",
        output_path="C:\\out\\b_comp.mp4",
        settings={"codec": "libx264"},
    )
    assert qid2 != qid1

    items = tq.list_items()
    assert [i["queue_id"] for i in items] == [qid1, qid2]  # orden de encolado
    assert tq.first_pending()["queue_id"] == qid1

    assert tq.set_status(qid1, "running")
    assert tq.first_pending()["queue_id"] == qid2
    assert tq.set_status(qid1, "done")
    assert tq.first_pending()["queue_id"] == qid2

    got = tq.get_item(qid1)
    assert got["status"] == "done"
    assert got["settings"]["codec"] == "h264_nvenc"
    assert got["ai_engines"] == {"Upscale": "realesrgan-x4"}
    assert got["pipeline_order"] == ["Upscale"]

    assert tq.remove(qid2)
    assert tq.get_item(qid2) is None
    assert tq.count() == 1

    # Failsafe: archivo corrupto -> listas vacías sin excepción.
    (tmp_path / "queue.json").write_text("{not json", encoding="utf-8")
    assert tq.list_items() == []
    assert tq.first_pending() is None
    assert tq.count() == 0


def test_task_queue_items_are_independent_snapshots(tmp_path, monkeypatch):
    """Cada item conserva SU config, aunque se encole otro después."""
    import src.task_queue as tq

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid1 = tq.enqueue(
        name="a.mp4", input_path="C:\\in\\a.mp4",
        output_path="C:\\out\\a.mp4",
        settings={"codec": "h264_nvenc", "audio_boost": True},
        ai_engines={"Upscale": "eng-x2"},
    )
    qid2 = tq.enqueue(
        name="b.mp4", input_path="C:\\in\\b.mp4",
        output_path="C:\\out\\b.mp4",
        settings={"codec": "libx264", "audio_boost": False},
        ai_engines={"Upscale": "eng-x4"},
    )
    assert tq.get_item(qid1)["settings"]["codec"] == "h264_nvenc"
    assert tq.get_item(qid2)["settings"]["codec"] == "libx264"
    assert tq.get_item(qid1)["ai_engines"] == {"Upscale": "eng-x2"}
    assert tq.get_item(qid2)["ai_engines"] == {"Upscale": "eng-x4"}
    # Duplicados permitidos (mismo input/output) -> ids distintos.
    qid3 = tq.enqueue(
        name="a.mp4", input_path="C:\\in\\a.mp4",
        output_path="C:\\out\\a.mp4", settings={},
    )
    assert qid3 != qid1
    assert tq.count() == 3


def test_add_to_queue_batches_multiple_videos_same_config(tmp_path, monkeypatch):
    """_add_to_queue con varios videos seleccionados encola TODOS con la
    misma config (snapshot único de settings + cadena IA + pipeline)."""
    import src.task_queue as tq
    from src.ui.main_window import MainWindow

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))

    v1 = tmp_path / "a.mp4"
    v2 = tmp_path / "b.mkv"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    v1.write_bytes(b"x")
    v2.write_bytes(b"x")

    mw = MainWindow.__new__(MainWindow)
    mw.input_paths = [str(v1), str(v2)]
    mw.input_path = str(v1)
    mw.output_dir = str(out_dir)
    mw.worker = None
    mw._maybe_ffmpeg_health_check = lambda: True
    mw._remember_runtime_prefs = lambda s: None
    messages = []
    mw._on_status_message = messages.append

    class _Panel:
        def rebuild_queue(self, items):
            self.items = items

    mw.tasks_panel = _Panel()

    class _SettingsPanel:
        def get_settings(self):
            return {
                "format": "mp4",
                "output_name": "",
                "codec": "h264_nvenc",
                "resolution": "original",
            }

    mw.settings_panel = _SettingsPanel()

    class _Workflow:
        def get_pipeline(self):
            return ["Import", "Upscale", "Compress"]

        def get_selected_engines(self):
            return {"Upscale": {"engine_id": "upscale-realesrgan-x4plus",
                                "model_path": None, "scale": 4}}

    mw.workflow = _Workflow()

    mw._add_to_queue()

    items = tq.list_items()
    assert len(items) == 2
    # Orden de selección preservado.
    assert items[0]["input_path"] == str(v1)
    assert items[1]["input_path"] == str(v2)
    # Misma config (mismo snapshot) en ambos.
    assert items[0]["settings"]["codec"] == "h264_nvenc"
    assert items[1]["settings"]["codec"] == "h264_nvenc"
    assert items[0]["ai_engines"] == items[1]["ai_engines"]
    assert items[0]["pipeline_order"] == items[1]["pipeline_order"] == \
        ["Import", "Upscale", "Compress"]
    # Outputs distintos por archivo.
    assert items[0]["output_path"] == str(out_dir / "a_compressed.mp4")
    assert items[1]["output_path"] == str(out_dir / "b_compressed.mp4")
    assert "Queued 2 videos" in messages[-1]


# ---------------------------------------------------------------------------
# Preview concurrente con el render principal (cola / compress)
# ---------------------------------------------------------------------------


def _ui_button_stub(mw):
    """Crea botones reales (QPushButton) en un MainWindow sin UI completa."""
    from PySide6.QtWidgets import QPushButton

    mw.btn_compress = QPushButton("Compress")
    mw.btn_preview = QPushButton("Preview")
    mw.btn_abort = QPushButton("Abort")


class _FakeSupervisor:
    def stop_all(self, grace_seconds=0, kill_seconds=0):
        pass


class _FakeRunningWorker:
    """Worker falso: isRunning() controlable, sin QThread real."""

    def __init__(self, running=False):
        self._running = running
        self.abort_event = threading.Event()
        self.output_path = None
        self._procs = []
        self._proc = None
        self.supervisor = _FakeSupervisor()

    def isRunning(self):
        return self._running

    def wait(self, *a, **k):
        return True

    def terminate(self):
        pass


class _FakeLabel:
    def __init__(self):
        self.text = ""

    def setText(self, t):
        self.text = t


def test_update_action_buttons_preview_stays_enabled_during_render(qapp):
    """El helper de botones mantiene Preview activo durante un render
    (worker principal corriendo) y sólo lo bloquea con otro preview."""
    from src.ui.main_window import MainWindow

    mw = MainWindow.__new__(MainWindow)
    _ui_button_stub(mw)
    mw.input_path = "/tmp/video.mp4"
    mw.worker = None
    mw.preview_worker = None

    mw._update_action_buttons()
    assert mw.btn_compress.isEnabled() is True
    assert mw.btn_preview.isEnabled() is True
    assert mw.btn_abort.isEnabled() is False

    # Render principal en curso: Compress/Abort cambian, Preview NO se bloquea.
    mw.worker = _FakeRunningWorker(running=True)
    mw._update_action_buttons()
    assert mw.btn_compress.isEnabled() is False
    assert mw.btn_preview.isEnabled() is True
    assert mw.btn_abort.isEnabled() is True

    # Preview en vuelo: Preview se bloquea, Abort sigue activo.
    mw.preview_worker = _FakeRunningWorker(running=True)
    mw._update_action_buttons()
    assert mw.btn_preview.isEnabled() is False
    assert mw.btn_abort.isEnabled() is True

    # Sin vídeo seleccionado, nada se habilita.
    mw.input_path = None
    mw.worker = None
    mw.preview_worker = None
    mw._update_action_buttons()
    assert mw.btn_compress.isEnabled() is False
    assert mw.btn_preview.isEnabled() is False
    assert mw.btn_abort.isEnabled() is False


def test_preview_launches_while_main_render_running(qapp, monkeypatch):
    """_preview lanza el preview aunque el worker principal esté corriendo,
    y rechaza un segundo preview concurrente."""
    from src.ui.main_window import MainWindow

    mw = MainWindow.__new__(MainWindow)
    _ui_button_stub(mw)
    mw.input_path = "/tmp/video.mp4"
    mw.worker = _FakeRunningWorker(running=True)
    mw.preview_worker = None
    mw.preview_time_edit = type("E", (), {"text": lambda self: "", "setText": lambda self, t: None})()
    mw._maybe_ffmpeg_health_check = lambda: True
    mw._remember_runtime_prefs = lambda s: None
    launched = []
    mw._run_preview_worker = (
        lambda settings, ai_engines=None: launched.append(settings)
    )
    messages = []
    mw._on_status_message = messages.append

    class _SettingsPanel:
        def get_settings(self):
            return {"codec": "h264_nvenc"}

    class _Workflow:
        def get_pipeline(self):
            return ["Import", "Compress"]

        def get_selected_engines(self):
            return {}

    mw.settings_panel = _SettingsPanel()
    mw.workflow = _Workflow()
    monkeypatch.setattr("src.ui.main_window.persist_last_job", lambda **k: None)

    mw._preview()
    assert launched, "preview debería lanzarse con un render en curso"

    # Segundo preview mientras el primero corre: ignorado.
    mw.preview_worker = _FakeRunningWorker(running=True)
    mw._preview()
    assert len(launched) == 1
    assert messages and "already running" in messages[-1]


def test_accept_video_paths_resyncs_buttons(qapp, tmp_path):
    """Seleccionar vídeo re-sincroniza los botones (cura el estado atascado
    de rutas asíncronas que no llegaron a re-habilitar)."""
    from src.ui.main_window import MainWindow

    video = tmp_path / "video.mp4"
    video.write_bytes(b"x")

    mw = MainWindow.__new__(MainWindow)
    _ui_button_stub(mw)
    mw.worker = None
    mw.preview_worker = None
    mw.input_path = None
    mw.input_paths = []
    mw.status_label = _FakeLabel()
    mw._update_original_bitrate = lambda p: None

    # Estado atascado: botones deshabilitados pese a no haber worker.
    mw.btn_compress.setEnabled(False)
    mw.btn_preview.setEnabled(False)
    mw.btn_abort.setEnabled(False)

    mw._accept_video_paths([str(video)])
    assert mw.btn_compress.isEnabled() is True
    assert mw.btn_preview.isEnabled() is True
    assert mw.btn_abort.isEnabled() is False


def test_abort_running_worker_falls_back_to_preview():
    """Abort sin render principal aborta el preview en vuelo."""
    from src.ui.main_window import MainWindow

    mw = MainWindow.__new__(MainWindow)
    mw.worker = None
    mw.preview_worker = _FakeRunningWorker(running=True)

    assert mw._abort_running_worker(cleanup_partial_output=True) is True
    assert mw.preview_worker.abort_event.is_set()

    # Nada corriendo -> False (no aborta nada).
    mw.preview_worker = _FakeRunningWorker(running=False)
    assert mw._abort_running_worker(cleanup_partial_output=True) is False


def test_output_path_batch_with_fixed_name_avoids_collision(tmp_path, monkeypatch):
    """Un output_name fijo + varios videos -> nombres por archivo."""
    from src.ui.main_window import MainWindow

    v1 = tmp_path / "one.mp4"
    v2 = tmp_path / "two.mp4"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    v1.write_bytes(b"x")
    v2.write_bytes(b"x")

    mw = MainWindow.__new__(MainWindow)
    mw.input_paths = [str(v1), str(v2)]
    mw.input_path = str(v1)
    mw.output_dir = str(out_dir)

    class _SettingsPanel:
        def get_settings(self):
            return {"format": "mkv", "output_name": "final"}

    mw.settings_panel = _SettingsPanel()

    assert mw._get_output_path(str(v1)) == str(out_dir / "final_one.mkv")
    assert mw._get_output_path(str(v2)) == str(out_dir / "final_two.mkv")
    # Sin nombre fijo: default <base>_compressed
    mw.settings_panel = _SettingsPanel()
    mw.settings_panel.get_settings = lambda: {"format": "mp4", "output_name": ""}
    assert mw._get_output_path(str(v1)) == str(out_dir / "one_compressed.mp4")


def test_tasks_panel_queue_tab_smoke(qapp):
    """Pestaña Queue: rebuild, estados, quitar y limpiar sin crashear."""
    from src.ui.tasks_panel import TasksPanel

    panel = TasksPanel()
    # Con jobs en cola, Start queue DEBE estar habilitado (antes quedaba
    # deshabilitado para siempre hasta que una cola terminara).
    panel.rebuild_queue([
        {"queue_id": "q1", "name": "movie1.mp4", "status": "queued",
         "input_path": "/in/movie1.mp4", "output_path": "/out/movie1.mp4",
         "pipeline_order": ["Import", "Upscale", "Compress"],
         "ai_engines": {"Upscale": {"engine_id": "upscale-realesrgan-x4plus",
                                    "model_path": "/models/realesrgan-x4plus.pth",
                                    "scale": 2}},
         "settings": {"codec": "h264_nvenc", "bitrate": "5000",
                      "resolution": "1920x1080", "format": "mp4",
                      "audio_boost": True, "audio_codec": "aac"}},
        {"queue_id": "q2", "name": "movie2.mp4", "status": "queued"},
    ])
    assert "q1" in panel._queue_rows and "q2" in panel._queue_rows
    assert panel.btn_start_queue.isEnabled() is True
    assert panel._queue_progress_label.text() == "2 job(s) queued"
    # El snapshot completo está disponible para el tooltip desplegable.
    details_html = panel._queue_rows["q1"]._details.text()
    assert "movie1.mp4" in details_html
    assert "realesrgan-x4plus" in details_html
    assert "h264_nvenc" in details_html
    assert "Audio" in details_html
    assert "Pipeline" in details_html

    panel.set_queue_status("q1", "running")
    assert panel._queue_rows["q1"].pill.text() == "RUNNING"
    # Auto-expand al pasar a "running" para que el usuario vea qué se comprime.
    assert panel._queue_rows["q1"].is_expanded() is True
    panel.set_queue_status("q1", "done")
    assert panel._queue_rows["q1"].pill.text() == "DONE \u2713"

    # En marcha: botón deshabilitado + barra visible con el total. El panel
    # se muestra y se selecciona la pestaña Queue para que isVisible() sea
    # fiable (la barra vive dentro de un QTabWidget).
    panel.show()
    panel.tabs.setCurrentIndex(2)  # pestaña Queue
    from PySide6.QtWidgets import QApplication
    QApplication.processEvents()
    # El "¿hay pasada?" lo tiene su dueño, no el panel: aqui se cablea igual
    # que lo hace MainWindow al construirlo, y el boton se apaga porque el
    # dueño dice que si, no porque se le avise aparte.
    from src.ui.main_window import QueueRun
    run = QueueRun()
    panel.set_queue_pass(run)
    run.start(2)
    panel.set_queue_running(True, total=2)
    assert panel.btn_start_queue.isEnabled() is False
    assert panel._queue_progress_bar.isVisible()
    assert panel._queue_progress_label.text() == "Queue running: 0/2 done"
    panel.set_queue_progress(1, 2)
    assert panel._queue_progress_label.text() == "Queue: 1/2 done"
    panel.set_queue_progress(2, 2)
    assert panel._queue_progress_label.text() == "Queue finished"
    run.stop()
    panel.set_queue_running(False)
    assert panel.btn_start_queue.isEnabled() is True

    # Toggle colapsable: set_expanded apaga y enciende el panel de detalle.
    panel._queue_rows["q1"].set_expanded(False)
    assert panel._queue_rows["q1"]._details.isHidden() is True
    panel._queue_rows["q1"].set_expanded(True)
    assert panel._queue_rows["q1"]._details.isHidden() is False

    # Quitar un item vía la API pública (UI + persistencia no-crash).
    panel.remove_queue_item("q2")
    assert "q2" not in panel._queue_rows
    assert "q1" in panel._queue_rows

    panel.clear_queue_rows()
    assert panel._queue_rows == {}
    assert panel.btn_start_queue.isEnabled() is False
    assert panel._queue_progress_label.text() == "No queued jobs"


def test_task_queue_cancel_one_item(tmp_path, monkeypatch):
    """``cancel`` quita SÓLO el item pedido y dice qué pasó con él."""
    import src.task_queue as tq

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    keep = tq.enqueue(name="keep.mp4", input_path="/in/keep.mp4",
                      output_path="/out/keep.mp4", settings={})
    drop = tq.enqueue(name="drop.mp4", input_path="/in/drop.mp4",
                      output_path="/out/drop.mp4", settings={})

    assert tq.cancel("no-existe") == "not_found"
    assert tq.cancel(drop) == "cancelled"
    assert [i["queue_id"] for i in tq.list_items()] == [keep]
    assert tq.first_pending()["queue_id"] == keep

    # En marcha: NO se borra (el render sigue vivo hasta que lo pare quien
    # llama); queda marcado aborted para que su cierre tenga dónde escribir.
    assert tq.set_status(keep, "running") is True
    assert tq.is_active(keep) is True
    assert tq.cancel(keep) == "aborted"
    assert tq.get_item(keep)["status"] == "aborted"
    assert tq.get_item(keep)["error"] == "Cancelled by user."
    assert tq.is_active(keep) is False

    # Terminal: se queda donde está para que la UI decida si lo descarta.
    assert tq.cancel(keep) == "finished"
    assert tq.get_item(keep)["status"] == "aborted"


def test_queue_row_cancel_button_state_follows_status(qapp):
    """El ``✕`` de cada fila siempre se puede pulsar y dice qué va a hacer."""
    from src.ui.tasks_panel import QueueRow

    row = QueueRow("q1", "movie.mp4")
    row.set_status("queued")
    assert row.btn_remove.isEnabled() is True
    assert "Cancel" in row.btn_remove.toolTip()

    row.set_status("running")
    assert row.btn_remove.isEnabled() is True
    assert "Stop this render" in row.btn_remove.toolTip()

    # Un job terminado no se cancela (no hay render), pero sí se quita de
    # la lista: el botón no se apaga, cambia de tarea.
    row.set_status("done")
    assert row.btn_remove.isEnabled() is True
    assert "finished" in row.btn_remove.toolTip()


def test_queue_row_cancel_button_emits_request(qapp, tmp_path, monkeypatch):
    """El ``✕`` pide la cancelación; no borra nada por su cuenta.

    Parar un render en marcha es cosa de quien tiene al worker (MainWindow),
    así que el panel sólo avisa del ``queue_id`` afectado.
    """
    import src.task_queue as tq
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="movie.mp4", input_path="/in/movie.mp4",
                     output_path="/out/movie.mp4", settings={})

    panel = TasksPanel()
    asked = []
    panel.cancel_requested.connect(asked.append)
    panel.rebuild_queue(tq.list_items())

    panel._queue_rows[qid].btn_remove.click()
    assert asked == [qid]
    # Sigue en la cola: nadie ha borrado nada todavía.
    assert qid in panel._queue_rows
    assert tq.get_item(qid)["status"] == "queued"


def test_cancel_pending_queue_item_drops_row_and_retargets_total(
    qapp, tmp_path, monkeypatch
):
    """Cancelar un job EN ESPERA lo saca de la lista y baja el total."""
    import src.task_queue as tq
    from src.ui.main_window import MainWindow, QueueRun
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    first = tq.enqueue(name="a.mp4", input_path="/in/a.mp4",
                       output_path="/out/a.mp4", settings={})
    second = tq.enqueue(name="b.mp4", input_path="/in/b.mp4",
                        output_path="/out/b.mp4", settings={})

    panel = TasksPanel()
    panel.rebuild_queue(tq.list_items())

    mw = MainWindow.__new__(MainWindow)
    mw.tasks_panel = panel
    mw._queue_run = QueueRun(active=True, total=2)
    panel.set_queue_pass(mw._queue_run)
    mw.worker = None
    mw._tray = None
    messages = []
    mw._on_status_message = messages.append

    mw._on_cancel_queue_item(second)

    assert second not in panel._queue_rows          # fuera de la lista
    assert tq.get_item(second) is None             # fuera del archivo
    assert first in panel._queue_rows              # el otro sigue ahí
    assert any("cancelled" in m for m in messages)
    # El total baja con el job cancelado: la barra no puede seguir
    # prometeniendo un render que el usuario ya no quiere.
    assert mw._queue_run.total == 1
    assert panel._queue_progress_label.text() == "Queue: 0/1 done"


def test_cancel_running_queue_item_aborts_worker_after_confirm(
    qapp, tmp_path, monkeypatch
):
    """Cancelar el job EN MARCHA para el render, previa confirmación."""
    from PySide6.QtWidgets import QMessageBox
    import src.task_queue as tq
    from src.ui.main_window import MainWindow, QueueRun
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="long.mp4", input_path="/in/long.mp4",
                     output_path="/out/long.mp4", settings={})
    assert tq.set_status(qid, "running") is True

    panel = TasksPanel()
    panel.rebuild_queue(tq.list_items())

    mw = MainWindow.__new__(MainWindow)
    mw.tasks_panel = panel
    mw._queue_run = QueueRun(active=True, total=1)
    panel.set_queue_pass(mw._queue_run)
    aborted = []
    mw._abort_running_worker = lambda cleanup_partial_output: (
        aborted.append(cleanup_partial_output) or True
    )
    mw._cleanup_after_abort = lambda: aborted.append("cleanup")
    advanced = []
    mw._advance_queue_after_worker = lambda *a: advanced.append(a)
    mw._on_status_message = lambda message: None

    asked = []
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: asked.append(a) or QMessageBox.No),
    )
    mw._on_cancel_queue_item(qid)
    assert len(asked) == 1                       # preguntó antes de parar
    assert aborted == []                          # y respeta el "No"
    assert tq.get_item(qid)["status"] == "running"

    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: QMessageBox.Yes),
    )
    mw._on_cancel_queue_item(qid)
    assert aborted == [True, "cleanup"]           # paró el worker
    assert tq.get_item(qid)["status"] == "aborted"
    # La fila NO se borra (queda el veredicto) y su botón deja de prometer
    # que va a parar algo.
    assert qid in panel._queue_rows
    assert panel._queue_rows[qid].pill.text() == "ABORTED"
    # El avance lo cuenta el cierre del worker; si se contara aqui, la cola
    # sumaria dos veces el mismo job.
    assert advanced == []


def test_clear_queue_stops_the_running_render_first(qapp, tmp_path, monkeypatch):
    """Vaciar la cola con un render en marcha lo para ANTES de borrar el
    archivo: si no, su cierre se queda sin item al que escribir y la cola
    descuadra."""
    from PySide6.QtWidgets import QMessageBox
    import src.task_queue as tq
    from src.ui.main_window import MainWindow, QueueRun
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    running = tq.enqueue(name="run.mp4", input_path="/in/run.mp4",
                         output_path="/out/run.mp4", settings={})
    waiting = tq.enqueue(name="wait.mp4", input_path="/in/wait.mp4",
                         output_path="/out/wait.mp4", settings={})
    assert tq.set_status(running, "running") is True

    panel = TasksPanel()
    panel.rebuild_queue(tq.list_items())

    class _Worker:
        def isRunning(self):
            return True

    mw = MainWindow.__new__(MainWindow)
    mw.tasks_panel = panel
    mw._queue_run = QueueRun(active=True, total=2)
    panel.set_queue_pass(mw._queue_run)
    mw.worker = _Worker()
    stopped = []
    mw._abort_running_worker = lambda cleanup_partial_output: (
        stopped.append(running) or True
    )
    mw._cleanup_after_abort = lambda: None
    mw._advance_queue_after_worker = lambda *a: None
    mw._on_status_message = lambda message: None
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes)
    )

    mw._on_clear_queue()

    assert stopped == [running]      # parado, no solo borrado
    assert tq.list_items() == []     # archivo limpio
    assert panel._queue_rows == {}
    # Solo queda cerrar el render parado: ni 2/2 ni una barra prometerlo.
    # El panel ahora sabe que hay pasada en marcha (se lo pregunta al
    # dueño, no lleva su propio booleano), asi que no cae al texto de cola
    # vacia: lo que se le dice es la cuenta real que queda por cerrar.
    assert mw._queue_run.total == 1
    assert panel._queue_progress_label.text() == "Queue: 0/1 done"


# ---------------------------------------------------------------------------
# 11b. Cancelar tareas: el boton visible, la limpieza de terminadas y el
#     boton de la ficha de la pestana Tasks.
# ---------------------------------------------------------------------------
def test_queue_row_cancel_button_is_visible_and_delete_is_the_same_button(
    qapp, tmp_path, monkeypatch
):
    """El boton de la fila se VE, y Delete es literalmente el mismo boton."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    import src.task_queue as tq
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="movie.mp4", input_path="/in/movie.mp4",
                     output_path="/out/movie.mp4", settings={})

    panel = TasksPanel()
    asked = []
    panel.cancel_requested.connect(asked.append)
    panel.rebuild_queue(tq.list_items())

    row = panel._queue_rows[qid]
    btn = row.btn_remove
    # Visible de verdad: antes era un aspa de 26 px sin fondo ni borde sobre
    # el fondo de la fila, y en la app no se leia.
    assert btn.width() >= 28
    assert btn.height() >= 22
    assert "background" in btn.styleSheet()
    assert btn.accessibleName() == "Cancel this job"
    # El foco va a la fila (no al boton) para que Delete sirva en cualquier
    # parte de ella.
    assert row.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus

    row.setFocus()
    row.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete,
                                Qt.KeyboardModifier.NoModifier))

    assert asked == [qid]                      # el atajo pide lo mismo
    assert qid in panel._queue_rows            # y no borra nada por su cuenta
    assert tq.get_item(qid)["status"] == "queued"

    btn.click()
    assert asked == [qid, qid]                 # los dos gestos, una sola via


def test_purge_finished_only_drops_terminal(tmp_path, monkeypatch):
    """``purge_finished`` limpia lo terminado y NADA mas."""
    import src.task_queue as tq

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    done = tq.enqueue(name="a.mp4", input_path="/in/a.mp4",
                      output_path="/out/a.mp4", settings={})
    failed = tq.enqueue(name="b.mp4", input_path="/in/b.mp4",
                        output_path="/out/b.mp4", settings={})
    waiting = tq.enqueue(name="c.mp4", input_path="/in/c.mp4",
                         output_path="/out/c.mp4", settings={})
    running = tq.enqueue(name="d.mp4", input_path="/in/d.mp4",
                         output_path="/out/d.mp4", settings={})
    assert tq.set_status(done, "running") is True
    assert tq.set_status(done, "done") is True
    assert tq.set_status(failed, "running") is True
    assert tq.set_status(failed, "failed") is True
    assert tq.set_status(running, "running") is True

    assert tq.purge_finished() == 2
    assert [i["queue_id"] for i in tq.list_items()] == [waiting, running]
    # Idempotente: la segunda pasada no encuentra nada que quitar.
    assert tq.purge_finished() == 0
    assert len(tq.list_items()) == 2


def test_remove_finished_keeps_pending_and_running(qapp, tmp_path, monkeypatch):
    """"Remove finished" despeja la tanda sin tocar lo que sigue vivo."""
    import src.task_queue as tq
    from src.ui.main_window import MainWindow, QueueRun
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    first = tq.enqueue(name="a.mp4", input_path="/in/a.mp4",
                       output_path="/out/a.mp4", settings={})
    second = tq.enqueue(name="b.mp4", input_path="/in/b.mp4",
                        output_path="/out/b.mp4", settings={})
    waiting = tq.enqueue(name="c.mp4", input_path="/in/c.mp4",
                         output_path="/out/c.mp4", settings={})
    running = tq.enqueue(name="d.mp4", input_path="/in/d.mp4",
                         output_path="/out/d.mp4", settings={})
    assert tq.set_status(first, "running") is True
    assert tq.set_status(first, "done") is True
    assert tq.set_status(second, "running") is True
    assert tq.set_status(second, "done") is True
    assert tq.set_status(running, "running") is True

    panel = TasksPanel()
    panel.rebuild_queue(tq.list_items())
    assert panel.btn_remove_finished.isEnabled() is True   # hay DONE que quitar

    mw = MainWindow.__new__(MainWindow)
    mw.tasks_panel = panel
    mw._queue_run = QueueRun()
    panel.set_queue_pass(mw._queue_run)
    mw.worker = None
    mw._tray = None
    messages = []
    mw._on_status_message = messages.append

    mw._on_remove_finished()

    assert set(panel._queue_rows) == {waiting, running}
    assert [i["queue_id"] for i in tq.list_items()] == [waiting, running]
    assert panel._queue_progress_label.text() == "1 job(s) queued"
    assert any("2 finished" in m for m in messages)

    # Sin terminados que quitar, el boton se apaga (no queda nada que hacer).
    assert panel.btn_remove_finished.isEnabled() is False
    mw._on_remove_finished()
    assert len(tq.list_items()) == 2


def _queue_context_actions(panel, queue_id):
    """``(accion, etiqueta, activada)`` del menú de esa fila, sin separadores."""
    menu = panel._build_queue_context_menu(queue_id)
    return [
        (action, action.text(), action.isEnabled())
        for action in menu.actions()
        if not action.isSeparator()
    ]


def test_right_click_on_a_queue_row_opens_that_row_menu(qapp, tmp_path,
                                                        monkeypatch):
    """Clic derecho -> la fila pide su menu -> el panel lo monta y lo abre."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QContextMenuEvent
    import src.task_queue as tq
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="movie.mp4", input_path="/in/movie.mp4",
                     output_path="/out/movie.mp4", settings={})

    abiertos = []

    def fake_show(self, queue_id, pos):
        abiertos.append((queue_id, pos))

    monkeypatch.setattr(TasksPanel, "_show_queue_context_menu", fake_show)

    panel = TasksPanel()
    panel.rebuild_queue(tq.list_items())
    row = panel._queue_rows[qid]
    assert row.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu

    row.context_menu_requested.emit(qid, QPoint(120, 240))
    assert abiertos == [(qid, QPoint(120, 240))]

    # El evento real de Qt: la fila pide el foco (para que el Delete que vaya
    # después tire de ESTA fila) y pide el menu en coordenadas de pantalla.
    # Se mira que se pida, no que quede con foco: eso depende de que la
    # ventana esté activa, y offscreen nunca la activa.
    pedido_foco = []
    monkeypatch.setattr(row, "setFocus", lambda *a: pedido_foco.append(True))
    row.contextMenuEvent(QContextMenuEvent(
        QContextMenuEvent.Reason.Mouse, QPoint(5, 5), QPoint(120, 240),
    ))
    assert pedido_foco == [True]
    assert abiertos[-1] == (qid, QPoint(120, 240))


def test_queue_context_menu_verb_follows_the_row_status(qapp, tmp_path,
                                                        monkeypatch):
    """El menú no dice siempre "cancelar": dice lo que va a hacer de verdad."""
    import src.task_queue as tq
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="movie.mp4", input_path="/in/movie.mp4",
                     output_path="/out/movie.mp4", settings={})

    panel = TasksPanel()
    asked = []
    panel.cancel_requested.connect(asked.append)
    panel.rebuild_queue(tq.list_items())

    def primera_etiqueta():
        return _queue_context_actions(panel, qid)[0][1]

    assert primera_etiqueta() == "Cancel job"        # esperando: sale de la cola
    panel.set_queue_status(qid, "running")
    assert primera_etiqueta() == "Stop render"       # en marcha: para ffmpeg
    panel.set_queue_status(qid, "done")
    assert primera_etiqueta() == "Remove from list"  # terminado: solo ocupa

    # Las tres son el mismo gesto que el aspa: una sola signal, no dos caminos
    # que puedan dejar de parecerse.
    for _ in range(3):
        panel._build_queue_context_menu(qid).actions()[0].trigger()
    assert asked == [qid, qid, qid]


def test_queue_context_menu_opens_output_folder_and_copies_path(qapp, tmp_path,
                                                                monkeypatch):
    """Las dos acciones de rutas van a lo que dicen, y al item de esa fila."""
    from PySide6.QtWidgets import QApplication
    import src.task_queue as tq
    import src.ui.tasks_panel as tp
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    salida = tmp_path / "renders"
    entrada = tmp_path / "origen"
    qid = tq.enqueue(name="movie.mp4", input_path=str(entrada / "movie.mp4"),
                     output_path=str(salida / "movie.mp4"), settings={})

    abiertas = []
    monkeypatch.setattr(tp, "open_folder",
                        lambda path, *a, **k: abiertas.append(path))

    panel = TasksPanel()
    panel.rebuild_queue(tq.list_items())
    acciones = _queue_context_actions(panel, qid)

    assert [label for _a, label, _on in acciones] == [
        "Cancel job", "Open output folder", "Copy path",
    ]
    assert all(activada for _a, _label, activada in acciones)

    acciones[1][0].trigger()
    assert abiertas == [str(salida)]     # la carpeta de SALIDA, no la de origen

    acciones[2][0].trigger()
    assert QApplication.clipboard().text() == str(salida / "movie.mp4")


def test_queue_context_menu_path_actions_are_disabled_without_paths(qapp):
    """Sin rutas no hay nada que abrir ni que copiar: se apagan, no rompen."""
    from src.ui.tasks_panel import TasksPanel

    panel = TasksPanel()
    panel._queue_row("sin-rutas", "orphan.mp4").set_details({"name": "orphan.mp4"})

    assert [
        (label, activada)
        for _a, label, activada in _queue_context_actions(panel, "sin-rutas")
    ] == [
        ("Cancel job", True),          # siempre se puede quitar la fila
        ("Open output folder", False),  # no hay de dónde abrir nada
        ("Copy input path", False),
    ]


def test_queue_run_owns_the_pass_state_and_the_panel_only_asks(qapp):
    """Un solo dueño: el panel no guarda copia, se lo pregunta."""
    from src.ui.main_window import QueueRun
    from src.ui.tasks_panel import TasksPanel

    # Los tres campos NACEN, sin valor de regalía que envolver en un getattr.
    run = QueueRun()
    assert (run.active, run.done, run.total) == (False, 0, 0)

    run.start(3)
    assert (run.active, run.done, run.total) == (True, 0, 3)
    assert run.count_done() == 1
    assert run.count_done() == 2
    assert (run.done, run.total) == (2, 3)

    run.stop()
    assert run.active is False
    assert (run.done, run.total) == (2, 3)   # el resumen necesita la cuenta

    # El total nunca baja de lo hecho: si bajara, la barra dice "3/2 done".
    run.retarget(0, 0)
    assert run.total == 2
    run.retarget(4, 1)
    assert run.total == 7

    # Cola vaciada a mitad: solo queda el render parado por cerrar.
    run.settle_to_work_left(1)
    assert run.total == 3

    # El panel no tiene el atributo: si lo tuviera, dos copias que alguien
    # tendria que acordarse de mantener al dia.
    panel = TasksPanel()
    assert not hasattr(panel, "_queue_running")
    panel.set_queue_pass(run)
    panel._queue_row("q", "job.mp4")
    panel._sync_queue_state()
    assert panel.btn_start_queue.isEnabled() is True

    run.start(1)
    panel._sync_queue_buttons()            # lo que hace ``set_queue_running``
    assert panel.btn_start_queue.isEnabled() is False
    run.stop()
    panel._sync_queue_buttons()
    assert panel.btn_start_queue.isEnabled() is True


def test_task_card_remove_button_stops_running_render_after_confirm(
    qapp, tmp_path, monkeypatch
):
    """El boton de una ficha EN MARCHA para el render, previa confirmacion."""
    from PySide6.QtWidgets import QMessageBox
    import src.task_queue as tq
    from src.ui.main_window import MainWindow, QueueRun
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="long.mp4", input_path="/in/long.mp4",
                     output_path="/out/long.mp4", settings={})
    assert tq.set_status(qid, "running") is True

    panel = TasksPanel()
    panel.rebuild_queue(tq.list_items())
    panel.get_or_create(qid, "long.mp4").set_running()
    assert panel._cards[qid].btn_remove.toolTip() == "Stop this render"

    class _Worker:
        task_id = qid

        def isRunning(self):
            return True

    mw = MainWindow.__new__(MainWindow)
    mw.tasks_panel = panel
    mw._queue_run = QueueRun()
    panel.set_queue_pass(mw._queue_run)
    mw.worker = _Worker()
    # __new__ no pasa por _setup_ui: la conexion la hace la app al arrancar.
    panel.cancel_task_requested.connect(mw._on_cancel_task)
    stopped = []
    mw._abort_running_worker = lambda cleanup_partial_output: (
        stopped.append(cleanup_partial_output) or True
    )
    mw._cleanup_after_abort = lambda: stopped.append("cleanup")
    messages = []
    mw._on_status_message = messages.append

    asked = []
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: asked.append(a) or QMessageBox.No),
    )
    panel._cards[qid].btn_remove.click()
    assert len(asked) == 1                    # pregunta antes de parar
    assert stopped == []
    assert qid in panel._cards                 # la ficha sigue viva

    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes)
    )
    panel._cards[qid].btn_remove.click()
    assert stopped == [True, "cleanup"]        # paro el worker de verdad
    assert any("cancelled" in m for m in messages)
    # Delega en el camino de la fila: el item queda marcado aborted.
    assert tq.get_item(qid)["status"] == "aborted"
    assert qid in panel._cards


def test_task_card_remove_button_drops_finished_history_entry(
    qapp, tmp_path, monkeypatch
):
    """Terminada la ficha, su boton quita la entrada del historico."""
    from PySide6.QtWidgets import QMessageBox
    import src.task_history as th
    from src.ui.main_window import MainWindow, QueueRun
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "history.json"))
    th.start_task("t1", "movie.mp4", "/in/movie.mp4")
    th.finish_task("t1", "completed")
    th.start_task("t2", "other.mp4", "/in/other.mp4")
    th.finish_task("t2", "completed")

    panel = TasksPanel()
    panel.rebuild(list(th.list_tasks()))
    panel.get_or_create("t1", "movie.mp4").finish("success")
    assert panel._cards["t1"].btn_remove.toolTip() == (
        "Remove this task from the list"
    )

    class _Worker:
        task_id = "otro"

        def isRunning(self):
            return False

    mw = MainWindow.__new__(MainWindow)
    mw.tasks_panel = panel
    mw.worker = _Worker()
    panel.cancel_task_requested.connect(mw._on_cancel_task)
    messages = []
    mw._on_status_message = messages.append

    asked = []
    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: asked.append(a) or QMessageBox.Yes),
    )
    panel._cards["t1"].btn_remove.click()

    # Quitar una ficha ya terminada no tira trabajo: no se pregunta.
    assert asked == []
    assert "t1" not in panel._cards
    assert th.get_task("t1") is None
    assert th.get_task("t2") is not None        # el otro historico sigue
    assert any("removed from history" in m for m in messages)


def test_tasks_panel_min_width_still_fits_the_sidebar(qapp):
    """El panel lateral tiene que caber en los 320 px que le pide el splitter.

    Meter un tercer boton etiquetado en la fila de Start/Clear，推动o el
    ancho minimo del panel a 503 px, y el splitter ya no podia darle los
    320 de ``setSizes([980, 320])``: la columna principal se quedaba sin
    sitio (que es justo lo que mas falta hace). Este test es el techo.
    """
    from src.ui.tasks_panel import TasksPanel

    panel = TasksPanel()
    assert panel.minimumSizeHint().width() <= 320, (
        "el panel lateral necesita %d px y el splitter solo le da 320"
        % panel.minimumSizeHint().width()
    )


def test_task_card_cancel_marks_a_non_queue_render_aborted(qapp, tmp_path,
                                                          monkeypatch):
    """Cancelar un render que NO es de la cola marca la ficha al instante.

    Antes de esto la ficha se quedaba diciendo RUNNING hasta que el worker
    emitia ``finished``; y no vale la pena esperar a ese momento para decir
    lo que ya se sabe.
    """
    from PySide6.QtWidgets import QMessageBox
    import src.task_history as th
    from src.ui.main_window import MainWindow, QueueRun
    from src.ui.tasks_panel import TasksPanel

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "history.json"))
    th.start_task("solo", "preview.mp4", "/in/preview.mp4")

    panel = TasksPanel()
    panel.get_or_create("solo", "preview.mp4").set_running()

    class _Worker:
        task_id = "solo"

        def isRunning(self):
            return True

    mw = MainWindow.__new__(MainWindow)
    mw.tasks_panel = panel
    mw._queue_run = QueueRun()
    panel.set_queue_pass(mw._queue_run)
    mw.worker = _Worker()
    panel.cancel_task_requested.connect(mw._on_cancel_task)
    stopped = []
    mw._abort_running_worker = lambda cleanup_partial_output: (
        stopped.append(cleanup_partial_output) or True
    )
    mw._cleanup_after_abort = lambda: None
    mw._on_status_message = lambda message: None
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes)
    )

    panel._cards["solo"].btn_remove.click()

    assert stopped == [True]
    assert panel._cards["solo"]._status_label.text() == "ABORTED"
    # El cierre del historial sigue siendo de _on_worker_finished: aqui solo
    # se marca la ficha, para no dejar al writer de fases sin tarea a medias.
    assert th.get_task("solo") is not None
    assert "solo" in panel._cards


def test_task_history_remove_task(tmp_path, monkeypatch):
    """``remove_task`` borra una entrada y solo esa."""
    import src.task_history as th

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "history.json"))
    th.start_task("t1", "a.mp4", "/in/a.mp4")
    th.start_task("t2", "b.mp4", "/in/b.mp4")

    assert th.remove_task("no-existe") is False
    assert th.remove_task("") is False
    assert th.remove_task("t1") is True
    assert th.get_task("t1") is None
    assert [t["task_id"] for t in th.list_tasks()] == ["t2"]


# ---------------------------------------------------------------------------
# 12. Model scale: filename parsing + target scale honored by engines
# ---------------------------------------------------------------------------


def test_parse_model_scale_from_name_real_world_names():
    """Escalas extraídas de nombres reales de pesos del ecosistema.

    El nombre es sólo una PISTA: la escala de verdad se lee del fichero
    (``detect_model_file_scale``), porque estos nombres no siempre dicen la
    verdad.
    """
    from src.ai.architectures import parse_scale_from_name as _ps

    assert _ps("RealESRGAN_x4plus.pth") == 4
    assert _ps("realesr-animevideov3-x4.pth") == 4
    assert _ps("realesr-animevideov3-x2.pth") == 2
    assert _ps("realesr-animevideov3-x3.pth") == 3
    assert _ps("realesr-general-x4v3.pth") == 4
    assert _ps("4x-UltraSharp.pth") == 4
    assert _ps("Real_CUGAN_x2.pth") == 2
    assert _ps("realesrgan-x4plus-anime-6b.pth") == 4
    assert _ps("RealESRGAN_x4plus_anime_6B.pth") == 4
    assert _ps("Real-CUGAN_x3_no_denoise.pth") == 3
    assert _ps("realesr_animevideov3_x4_plus.pth") == 4


def test_parse_model_scale_from_name_unknown_returns_one():
    from src.ai.architectures import parse_scale_from_name as _ps

    assert _ps("model.safetensors") == 1
    assert _ps("SwinIR_003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L.pth") == 1
    assert _ps("") == 1


def test_detect_file_scale_marks_whether_it_was_proven(tmp_path, monkeypatch):
    """La UI sólo ofrece factores PROBADOS; el nombre sólo entra como pista."""
    import src.ai.architectures as arch
    from src.ui.workflow_widget import _detect_file_scale

    monkeypatch.setattr(arch, "_scales_path", lambda: str(tmp_path / "scales.json"))
    monkeypatch.setattr(arch, "_SCALE_CACHE", {})

    path = _write_upscaler_onnx(tmp_path / "jamas-x2.onnx", 3)
    assert _detect_file_scale(path) == (3, True)

    # Sin poder inspeccionarlo: la pista del nombre, marcada como no probada.
    roto = tmp_path / "roto_x2.onnx"
    roto.write_bytes(b"nope")
    scale, proven = _detect_file_scale(str(roto))
    assert (scale, proven) == (2, False)
    assert _detect_file_scale(str(tmp_path / "nada_x8.pth")) == (8, False)
    assert _detect_file_scale(str(tmp_path / "model.pth")) == (1, False)


def test_pytorch_engine_get_scale_factor_honors_target(tmp_path, monkeypatch):
    """Con _target_scale menor que la nativa, get_scale_factor reporta la
    escala elegida por el usuario (x2 sobre un peso nativo x4)."""
    import src.ai.inference as inf
    from src.ai.inference import PyTorchInferenceEngine

    pth = tmp_path / "model.pth"
    pth.write_bytes(b"fake")

    # No necesitamos torch real: solo comprobamos el getter.
    class _Noop(PyTorchInferenceEngine):
        def load(self):
            self._scale = 4
            self._loaded = True
            return True

    monkeypatch.setattr(inf, "PyTorchInferenceEngine", _Noop)
    eng = inf.PyTorchInferenceEngine(str(pth), "upscale-realesr-animevideov3")
    assert eng.load() is True
    assert eng.get_scale_factor() == 4  # nativa sin target

    eng._target_scale = 2
    assert eng.get_scale_factor() == 2  # el usuario pidió x2

    eng._target_scale = 8  # target > nativa: no es válido, se queda nativa
    assert eng.get_scale_factor() == 4

    eng._target_scale = 2
    eng._scale = 2  # peso real x2 y pedido x2: sin cambio
    assert eng.get_scale_factor() == 2


def test_onnx_engine_get_scale_factor_honors_target():
    from src.ai.inference import ONNXRUNTIMEInferenceEngine

    eng = ONNXRUNTIMEInferenceEngine("", "onnxruntime")
    eng._input_shape = (1, 3, 64, 64)
    eng._output_shape = (1, 3, 256, 256)
    assert eng.get_scale_factor() == 4

    eng._target_scale = 2
    assert eng.get_scale_factor() == 2


# -----------------------------------------------------------------------
# 12b. Escala NATIVA de un modelo: se lee el fichero, no su nombre
# -----------------------------------------------------------------------
#
# El nombre y el catálogo mienten (``OmniSR_X2_DIV2K.onnx`` es un x8, los
# "x2plus" de AI-Forever son x4, el catálogo declaraba 2x/3x/4x para un
# .onnx que sólo hace x4). Un factor que el modelo no tiene significa pagar
# el upscale entero para tirar el resultado hacia abajo (perf-audit §3.5).


def _onnx_module():
    from src.runtimes.manager import import_local_runtime
    try:
        return import_local_runtime("onnx")
    except Exception as exc:  # pragma: no cover - entorno sin runtime
        pytest.skip(f"runtime de onnx no disponible: {exc}")


def _write_upscaler_onnx(path, scale, fixed_shapes=False):
    """ONNX mínimo que sube ``scale``x con formas dinámicas (como los SR reales)."""
    onnx = _onnx_module()
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, float(scale), float(scale)], dtype=np.float32), "sc"
    )
    node = helper.make_node("Resize", ["input", "", "sc"], ["output"], mode="nearest")
    h_in, w_in = (32, 32) if fixed_shapes else ("h", "w")
    h_out, w_out = (32 * scale, 32 * scale) if fixed_shapes else ("oh", "ow")
    graph = helper.make_graph(
        [node], "upscaler",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["n", 3, h_in, w_in])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["n", 3, h_out, w_out])],
        [scales],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))
    return str(path)


def _write_pixelshuffle_only_onnx(path):
    """Grafo con DepthToSpace pero SIN subir: no se puede probar nada."""
    onnx = _onnx_module()
    from onnx import TensorProto, helper

    node = helper.make_node("DepthToSpace", ["input"], ["output"],
                            mode="CRD", blocksize=4)
    graph = helper.make_graph(
        [node], "shuffle",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["n", 48, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["n", 3, "h", "w"])],
        [],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))
    return str(path)


def test_detect_onnx_scale_reads_the_graph_not_the_name(tmp_path):
    """Un x3 se detecta como x3 aunque el fichero se llame x2."""
    from src.ai.architectures import detect_onnx_scale

    path = _write_upscaler_onnx(tmp_path / "model-x2.onnx", 3)
    assert detect_onnx_scale(path) == 3


def test_detect_onnx_scale_uses_fixed_shapes_when_declared(tmp_path):
    from src.ai.architectures import detect_onnx_scale

    path = _write_upscaler_onnx(tmp_path / "fixed.onnx", 3, fixed_shapes=True)
    assert detect_onnx_scale(path) == 3


def test_detect_onnx_scale_does_not_invent_a_factor(tmp_path):
    """Sin ops de subida demostrables devuelve 1: no inventa un factor."""
    from src.ai.architectures import detect_onnx_scale

    assert detect_onnx_scale(_write_pixelshuffle_only_onnx(
        tmp_path / "shuffle.onnx")) == 1
    roto = tmp_path / "roto.onnx"
    roto.write_bytes(b"esto no es un onnx")
    assert detect_onnx_scale(str(roto)) == 1
    assert detect_onnx_scale(str(tmp_path / "no-existe.onnx")) == 1
    assert detect_onnx_scale("") == 1


def test_detect_onnx_scale_of_the_installed_x4_model():
    """El realesr-animevideov3 del repo es x4 de verdad (Resize 4 + DepthToSpace 4)."""
    from src.ai.architectures import detect_onnx_scale

    path = os.path.join("bin", "models", "Upscale", "realesr-animevideov3",
                        "realesr-animevideov3.onnx")
    if not os.path.isfile(path):
        pytest.skip("el modelo real no está instalado")
    assert detect_onnx_scale(path) == 4


def test_onnx_engine_reports_the_real_scale_of_a_dynamic_model(tmp_path):
    """Con formas dinámicas la engine decía x2 para un x4 real (la mitad de píxeles)."""
    from src.ai.inference import ONNXRUNTIMEInferenceEngine

    path = _write_upscaler_onnx(tmp_path / "x4.onnx", 4)
    eng = ONNXRUNTIMEInferenceEngine(path, "upscale-realesr-animevideov3")
    eng._input_shape = ["n", 3, "h", "w"]      # dinámicas, como los SR reales
    eng._output_shape = ["n", 3, "oh", "ow"]
    assert eng.get_scale_factor() == 4
    # Se midió una sola vez y se cachea.
    assert eng._native_scale == 4

    # Un target menor sigue mandando (el encoder se re-encaja a lo pedido).
    eng._target_scale = 2
    assert eng.get_scale_factor() == 2


def test_get_model_file_scale_caches_by_fingerprint(tmp_path, monkeypatch):
    """La UI escanea la carpeta en cada refresco: la escala no se re-mide cada vez."""
    import src.ai.architectures as arch

    monkeypatch.setattr(arch, "_scales_path", lambda: str(tmp_path / "scales.json"))
    monkeypatch.setattr(arch, "_SCALE_CACHE", {})

    path = tmp_path / "x4.onnx"
    _write_upscaler_onnx(path, 4)
    assert arch.get_model_file_scale(str(path)) == 4

    calls = []
    real = arch.detect_model_file_scale

    def _counting(target):
        calls.append(target)
        return real(target)

    monkeypatch.setattr(arch, "detect_model_file_scale", _counting)
    assert arch.get_model_file_scale(str(path)) == 4
    assert calls == [], "la segunda llamada debe salir de la caché"

    # Si el fichero cambia, la huella cambia y se vuelve a medir. (La huella
    # es tamaño + mtime, como la de model_ratings; por eso aquí se fuerza el
    # mtime en vez de confiar en la granularidad del reloj de ficheros.)
    _write_upscaler_onnx(path, 2)
    st = os.stat(path)
    os.utime(path, (st.st_atime + 10, st.st_mtime + 10))
    assert arch.get_model_file_scale(str(path)) == 2
    assert len(calls) == 1

    # Lo que no se puede inspeccionar cae en el fallback del llamante.
    roto = tmp_path / "roto.onnx"
    roto.write_bytes(b"nope")
    assert arch.get_model_file_scale(str(roto)) == 1
    assert arch.get_model_file_scale(str(roto), fallback=4) == 4
    assert arch.get_model_file_scale(str(tmp_path / "nada.onnx"), fallback=2) == 2

    # Y la caché se persiste de verdad (si el os.replace falla en silencio lo
    # único que se nota es un .tmp huérfano y la UI vuelve a medirlo todo).
    assert (tmp_path / "scales.json").is_file()
    assert not (tmp_path / "scales.json.tmp").exists()
    monkeypatch.setattr(arch, "_SCALE_CACHE", {})
    calls = []
    monkeypatch.setattr(arch, "detect_model_file_scale",
                        lambda p: calls.append(p) or 99)
    assert arch.get_model_file_scale(str(path)) == 2  # el x2 cacheado
    assert calls == [], "la caché en disco no se está usando"


def test_detect_model_file_scale_dispatch(tmp_path, monkeypatch):
    """La extensión decide cómo se lee: grafo para .onnx, tensores para el resto."""
    import src.ai.architectures as arch

    monkeypatch.setattr(arch, "_scales_path", lambda: str(tmp_path / "scales.json"))
    monkeypatch.setattr(arch, "_SCALE_CACHE", {})

    assert arch.detect_model_file_scale(
        _write_upscaler_onnx(tmp_path / "x3.onnx", 3)) == 3

    seen = {}

    def _fake_weights(path):
        seen["path"] = path
        return ("srvgg", 4)

    monkeypatch.setattr(arch, "detect_arch_and_scale", _fake_weights)
    pth = tmp_path / "cualquiera.pth"
    pth.write_bytes(b"pesos")
    assert arch.detect_model_file_scale(str(pth)) == 4
    assert seen["path"] == str(pth)

    monkeypatch.setattr(arch, "detect_arch_and_scale", lambda _p: (None, None))
    assert arch.detect_model_file_scale(str(pth)) == 1
    assert arch.detect_model_file_scale("") == 1


# ---------------------------------------------------------------------------
# 13. ONNX converter: descriptive failures + architecture support gating
# ---------------------------------------------------------------------------

def test_onnx_archs_support_set():
    from src.ai.architectures import (
        ONNX_CONVERTIBLE_ARCHS,
        arch_is_onnx_convertible,
        onnx_convertible_archs,
    )

    assert ONNX_CONVERTIBLE_ARCHS == frozenset({"omnisr", "rrdb", "srvgg", "cugan"})
    assert onnx_convertible_archs() is ONNX_CONVERTIBLE_ARCHS
    assert arch_is_onnx_convertible("rrdb") is True
    assert arch_is_onnx_convertible("srvgg") is True
    assert arch_is_onnx_convertible("cugan") is True
    assert arch_is_onnx_convertible("omnisr") is True
    assert arch_is_onnx_convertible("swinir") is False
    assert arch_is_onnx_convertible("nafnet") is False
    assert arch_is_onnx_convertible("") is False
    assert arch_is_onnx_convertible(None) is False


def test_catalog_arch_lookup_static_and_user(isolated_engines_state):
    from src.ai.registry import CATALOG_ARCH, get_catalog_arch

    assert CATALOG_ARCH["upscale-realesrgan-x4plus"] == "rrdb"
    assert CATALOG_ARCH["upscale-realesr-animevideov3"] == "srvgg"
    assert CATALOG_ARCH["upscale-omnisr-x4"] == "omnisr"
    assert CATALOG_ARCH["facerestore-gfpgan"] == "gfpgan"  # no convertible
    # Engines sin arquitectura conocida (o ya no en el catálogo) -> None
    assert get_catalog_arch("upscale-fsr31-2x") is None
    assert get_catalog_arch("") is None
    assert get_catalog_arch("no-existe-123") is None

    # Motores de usuario: arch detectada en user_models.json
    from src.ai.user_models import register
    register("user-upscale-foo", display_name="Foo", category="Upscale",
             hf_repo_id="x/y", arch="srvgg", scale=4)
    assert get_catalog_arch("user-upscale-foo") == "srvgg"

    # Enriquecido por iter_catalog/list_installed para consumo de la UI
    from src.ai.registry import iter_catalog, list_installed
    from src.ai.engines_state import mark_installed
    mark_installed("upscale-realesr-animevideov3")
    entries = list(iter_catalog())
    row = next(e for e in entries if e["engine_id"] == "upscale-realesr-animevideov3")
    assert row.get("arch") == "srvgg"


def test_load_checkpoint_prefers_weights_only_true(monkeypatch):
    """torch.load debe llamarse con weights_only=True por defecto, nunca
    con weights_only=False de primeras (seguridad contra pickle)."""
    torch = pytest.importorskip("torch")
    import src.ai.inference as inf

    calls = []

    def _fake_load(path, **kwargs):
        calls.append(kwargs.get("weights_only"))
        return {"fake": "state"}

    monkeypatch.setattr(torch, "load", _fake_load)
    assert inf.load_checkpoint_state_dict("/tmp/x.pth") == {"fake": "state"}
    assert calls == [True]


def test_load_checkpoint_refuses_unsafe_without_preference(monkeypatch):
    """Un checkpoint que requiere unpickling se rechaza con un mensaje claro
    a menos que el usuario active la preferencia explícitamente."""
    torch = pytest.importorskip("torch")
    import src.ai.inference as inf

    def _fake_load(path, **kwargs):
        if kwargs.get("weights_only") is True:
            raise RuntimeError(
                "Weights only load failed. Re-running torch.load with "
                "weights_only=False will likely succeed..."
            )
        return {"unsafe": True}

    monkeypatch.setattr(torch, "load", _fake_load)
    monkeypatch.setattr(inf.preferences, "get", lambda k, d=None: False)

    with pytest.raises(RuntimeError, match="cannot be loaded safely"):
        inf.load_checkpoint_state_dict("/tmp/x.pth")


def test_load_checkpoint_retries_unsafe_when_opted_in(monkeypatch):
    """Con la preferencia activa se reintenta con weights_only=False."""
    torch = pytest.importorskip("torch")
    import src.ai.inference as inf

    calls = []

    def _fake_load(path, **kwargs):
        wo = kwargs.get("weights_only")
        calls.append(wo)
        if wo is True:
            raise RuntimeError("Weights only load failed ...")
        return {"unsafe": True}

    monkeypatch.setattr(torch, "load", _fake_load)
    monkeypatch.setattr(inf.preferences, "get", lambda k, d=None: True)

    assert inf.load_checkpoint_state_dict("/tmp/x.pth") == {"unsafe": True}
    assert calls == [True, False]


def test_weights_only_restriction_detection():
    """_is_weights_only_restriction distingue el error de weights_only de
    un fichero corrupto (que no debe ofrecer el camino inseguro)."""
    from src.ai.inference import _is_weights_only_restriction

    assert _is_weights_only_restriction(
        RuntimeError("Weights only load failed. Re-running torch.load...")
    )
    assert _is_weights_only_restriction(
        RuntimeError("Unsupported global: GLOBAL foo.bar was not allowed")
    )
    assert _is_weights_only_restriction(
        RuntimeError("please load with weights_only=False")
    )
    assert not _is_weights_only_restriction(
        RuntimeError("invalid load key, 'v'.")
    )
    assert not _is_weights_only_restriction(OSError("No such file"))


def test_load_checkpoint_propagates_corrupt_file_error(monkeypatch):
    """Un fichero corrupto (no una restricción de weights_only) se propaga
    tal cual, sin la oferta de cargar inseguro."""
    torch = pytest.importorskip("torch")
    import src.ai.inference as inf

    def _fake_load(path, **kwargs):
        raise RuntimeError("invalid load key, 'v'.")

    monkeypatch.setattr(torch, "load", _fake_load)
    with pytest.raises(RuntimeError, match="invalid load key"):
        inf.load_checkpoint_state_dict("/tmp/x.pth")


def test_convert_pth_to_onnx_ex_reports_missing_file():
    from src.ai.inference import convert_pth_to_onnx_ex

    path, err = convert_pth_to_onnx_ex("Z:/no/such/weights.pth")
    assert path is None
    assert "not found" in err


def test_convert_pth_to_onnx_ex_reports_unknown_arch(tmp_path, local_store_runtime):
    """Un state_dict de arquitectura desconocida falla con razón legible,
    no con un error criptico del exporter."""
    torch = pytest.importorskip("torch")
    from src.ai.inference import convert_pth_to_onnx_ex

    m = torch.nn.Conv2d(3, 3, 3)
    pth = tmp_path / "unknown.pth"
    torch.save(m.state_dict(), pth)

    path, err = convert_pth_to_onnx_ex(str(pth))
    assert path is None
    assert "architecture" in err.lower()
    assert not (tmp_path / "unknown.onnx").exists()


def test_convert_pth_to_onnx_ex_reports_multichannel(tmp_path, local_store_runtime):
    """Modelos de entrada != 3 canales: razón clara y sin archivo .onnx."""
    torch = pytest.importorskip("torch")
    from src.ai.architectures import SRVGGNetCompact
    from src.ai.inference import convert_pth_to_onnx_ex

    m = SRVGGNetCompact(num_in_ch=12, num_out_ch=12, num_feat=4, num_conv=2, upscale=4)
    pth = tmp_path / "bad12ch.pth"
    torch.save(m.state_dict(), pth)

    path, err = convert_pth_to_onnx_ex(str(pth))
    assert path is None
    assert "12" in err
    assert not (tmp_path / "bad12ch.onnx").exists()


def test_convert_pth_to_onnx_ex_reuses_existing_good_onnx(tmp_path, local_store_runtime):
    """Si ya existe un .onnx de 3 canales, se reutiliza sin reconvertir."""
    torch = pytest.importorskip("torch")
    from src.ai.architectures import SRVGGNetCompact
    from src.ai.inference import convert_pth_to_onnx_ex

    m = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=4, num_conv=2, upscale=4)
    m.eval()
    pth = tmp_path / "model.pth"
    torch.save(m.state_dict(), pth)
    onnx_path = tmp_path / "model.onnx"
    torch.onnx.export(
        m, torch.randn(1, 3, 64, 64), str(onnx_path), opset_version=18,
        input_names=["input"], output_names=["output"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
        dynamo=False,  # exporter legacy (mismo camino que convert_pth_to_onnx_ex)
    )

    path, err = convert_pth_to_onnx_ex(str(pth))
    assert path == str(onnx_path)
    assert err == ""


def test_pick_weight_file_prefers_engine_matching_weight(tmp_path):
    """El repo de Real-ESRGAN trae 9 pesos; la selección debe coger el
    realesr-animevideov3.pth y no un RRDBNet de 67 MB (el bug que hacía
    fallar/convertir mal el modelo del usuario)."""
    from src.ai.inference import pick_weight_file

    d = tmp_path / "m"
    d.mkdir()
    for f in (
        "AI-Forever_x2plus.pth", "AI-Forever_x4plus.pth",
        "RealESRGAN_x2plus.pth", "RealESRGAN_x4plus.pth",
        "RealESRGAN_x4plus_anime_6B.pth", "RealESRNet_x4plus.pth",
        "realesr-animevideov3.pth", "realesr-general-wdn-x4v3.pth",
        "realesr-general-x4v3.pth",
    ):
        (d / f).write_bytes(b"x")

    picked = pick_weight_file(str(d), "upscale-realesr-animevideov3")
    assert picked == str(d / "realesr-animevideov3.pth")

    # Otros engine_ids del mismo repo apuntan a su propio peso.
    picked_general = pick_weight_file(str(d), "upscale-realesr-general-x4v3")
    assert picked_general == str(d / "realesr-general-x4v3.pth")


def test_pick_weight_file_root_preferred_on_ties(tmp_path):
    """A igual puntuación gana la raíz (orden estable, no el del walk)."""
    from src.ai.inference import pick_weight_file

    d = tmp_path / "m"
    (d / "sub").mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"x")
    (d / "sub" / "model.safetensors").write_bytes(b"x")

    assert pick_weight_file(str(d), "upscale-foo") == str(d / "model.safetensors")
    assert pick_weight_file(str(d), "upscale-foo", recursive=False) == str(d / "model.safetensors")
    assert pick_weight_file(str(d / "nonexistent"), "upscale-foo") is None


def test_onnx_worker_finds_matching_weight(tmp_path):
    """OnnxConvertWorker._find_weight_file elige el peso que coincide con el
    engine_id y no el primer .pth del walk (orden del filesystem)."""
    from src.ai.fetcher import OnnxConvertWorker

    d = tmp_path / "m"
    d.mkdir()
    for f in (
        "AI-Forever_x2plus.pth", "RealESRGAN_x4plus.pth",
        "realesr-animevideov3.pth", "realesr-general-x4v3.pth",
    ):
        (d / f).write_bytes(b"x")

    w = OnnxConvertWorker("upscale-realesr-animevideov3", str(d), "Upscale")
    assert w._find_weight_file() == str(d / "realesr-animevideov3.pth")


class _FakeORTIn:
    def __init__(self, shape):
        self.shape = shape


class _FakeORTSess:
    def __init__(self, shape):
        self._shape = shape

    def get_inputs(self):
        return [_FakeORTIn(self._shape)]


class _FakeORT:
    def __init__(self, shape):
        self._shape = shape

    def InferenceSession(self, path, providers=None):
        return _FakeORTSess(self._shape)


def test_onnx_input_channels_ok_three_state_semantics(monkeypatch):
    """El probe devuelve True (3ch), False (fijo != 3) o None (no se pudo
    verificar: onnxruntime ausente). None NO debe borrar archivos."""
    import src.ai.inference as inference
    from src.ai.inference import _onnx_input_channels_ok

    # El probe obtiene ORT a través de la frontera import_local_runtime
    # (solo módulos del store privado), que rechaza lo que llegue por
    # sys.modules: el fake se inyecta en la frontera, no en sys.modules.
    monkeypatch.setattr(
        inference, "import_local_runtime", lambda name: _FakeORT((1, 3, 64, 64))
    )
    assert _onnx_input_channels_ok("x.onnx") is True

    monkeypatch.setattr(
        inference, "import_local_runtime", lambda name: _FakeORT((1, 12, 64, 64))
    )
    assert _onnx_input_channels_ok("x.onnx") is False

    def _sin_runtime(name):
        raise ImportError("onnxruntime is not installed in the private store")

    monkeypatch.setattr(inference, "import_local_runtime", _sin_runtime)
    assert _onnx_input_channels_ok("x.onnx") is None


def test_convert_pth_to_onnx_ex_keeps_unverifiable_existing_onnx(tmp_path, monkeypatch):
    """Un .onnx SIN marca de versión ya no se reutiliza a ciegas.

    Antes se reutilizaba aunque no se pudiera verificar (onnxruntime ausente),
    con el argumento de que lo creó una conversión previa. El problema es que
    "conversión previa" puede significar "grafo equivocado": pasó con RRDBNet
    (LeakyReLU de más tras la suma residual), que cargaba sin quejarse y
    devolvía una imagen oscura y borrosa. Ahora:

      * el archivo NUNCA se destruye (si la re-exportación falla se restaura), y
      * la app prefiere fallar y caer a PyTorch antes que servir un grafo
        posiblemente incorrecto.
    """
    import sys
    from src.ai.inference import convert_pth_to_onnx_ex

    pth = tmp_path / "model.pth"
    pth.write_bytes(b"not-a-real-checkpoint")
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"existing-onnx")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    path, err = convert_pth_to_onnx_ex(str(pth))
    assert path is None and err, "no se puede reutilizar un .onnx sin marca"
    assert onnx.exists(), "el archivo viejo no se pierde nunca"
    assert not (tmp_path / "model.onnx.stale").exists()


def test_convert_pth_to_onnx_ex_removes_proven_bad_existing_onnx(tmp_path, monkeypatch):
    """Solo cuando el probe PRUEBA que el .onnx es de canales != 3 se borra
    (y si torch no está, la reconversión falla sin dejar archivos)."""
    import src.ai.inference as inference
    from src.ai.inference import convert_pth_to_onnx_ex

    pth = tmp_path / "model.pth"
    pth.write_bytes(b"x")
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"x")

    # ORT (fake) prueba canales != 3 -> borra el .onnx y re-convierte; torch
    # no está en el store de este entorno de test, así que la reconversión
    # falla sin dejar archivos.
    def _fake_runtime(name):
        if name == "onnxruntime":
            return _FakeORT((1, 12, 64, 64))
        raise ImportError(f"{name} is not installed in the private store")

    monkeypatch.setattr(inference, "import_local_runtime", _fake_runtime)

    path, err = convert_pth_to_onnx_ex(str(pth))
    assert path is None
    assert not onnx.exists()


def test_engines_state_backend_auto_default_and_set(isolated_engines_state):
    """Preferencia de motor por engine: default 'auto', persiste torch /
    onnxruntime y normaliza valores desconocidos."""
    import src.ai.engines_state as es

    assert es.get_backend("upscale-realesr-animevideov3") == "auto"
    assert es.get_state("upscale-realesr-animevideov3")["inference_backend"] == "auto"

    assert es.set_backend("upscale-realesr-animevideov3", "torch") is True
    assert es.get_backend("upscale-realesr-animevideov3") == "torch"

    assert es.set_backend("upscale-realesr-animevideov3", "ONNXRUNTIME") is True
    assert es.get_backend("upscale-realesr-animevideov3") == "onnxruntime"

    # Valores desconocidos caen a "auto".
    assert es.set_backend("upscale-realesr-animevideov3", "banana") is True
    assert es.get_backend("upscale-realesr-animevideov3") == "auto"

    # El estado en disco lo normaliza al leerlo.
    assert es.get_state("upscale-realesr-animevideov3")["inference_backend"] in (
        "auto", "torch", "onnxruntime",
    )


def test_get_model_path_torch_uses_pick_weight_file(tmp_path, monkeypatch):
    """get_model_path(..., 'torch') elige el peso que coincide con el
    engine_id usando el mismo scoring que el conversor ONNX."""
    from src.ai import engines_state as es
    from src.ai.inference import get_model_path

    d = tmp_path / "m"
    d.mkdir()
    for f in ("AI-Forever_x2plus.pth", "realesr-animevideov3.pth",
              "RealESRGAN_x4plus.pth"):
        (d / f).write_bytes(b"x")

    monkeypatch.setattr(es, "get_state", lambda eid: {
        "installed": True,
        "install_path": str(d),
        "onnx_converted": False,
        "onnx_path": None,
    })

    assert get_model_path("upscale-realesr-animevideov3", "torch") == str(
        d / "realesr-animevideov3.pth"
    )


# ---------------------------------------------------------------------------
# 14. ONNX conversion progress on the model row (background, non-blocking)
# ---------------------------------------------------------------------------


def _engine_row_dict(installed=True, converted=False, backend="auto"):
    return {
        "engine_id": "upscale-realesr-animevideov3",
        "display_name": "RealESR AnimeVideo v3 (fast, x2/x3/x4)",
        "category": "Upscale",
        "hf_url": "https://huggingface.co/leonelhs/realesrgan",
        "size_estimate": "~2.4 MB",
        "sample_shape": "1x3xHxW -> 1x3x(4H)x(4W)",
        "license": "BSD-3-Clause",
        "popularity_score": 88,
        "quality_score": 78,
        "is_implemented": True,
        "sentinel": "README.md",
        "arch": "srvgg",
        "state": {
            "installed": installed,
            "enabled": installed,
            "onnx_converted": converted,
            "onnx_path": None,
            "inference_backend": backend,
        },
    }


def test_engine_row_convert_progress_strip(qapp):
    """La franja de conversión ONNX de la fila muestra progreso, bloquea
    las acciones, emite cancelar y restaura al terminar; el error queda
    visible en rojo (sin diálogo modal)."""
    from src.ui.engine_row import EngineRow

    row = EngineRow(_engine_row_dict())
    assert row.conv_bar.isHidden()  # oculta por defecto

    cancelled = []
    row.cancel_convert_requested.connect(cancelled.append)

    row.set_converting(True, progress=15, status="Convirtiendo a ONNX...")
    assert not row.conv_bar.isHidden()
    assert row.conv_bar.value() == 15
    assert not row.conv_status.isHidden()
    assert row.conv_status.text() == "Convirtiendo a ONNX..."
    assert row.btn_cancel_convert.isEnabled()
    assert not row.btn_convert.isEnabled()
    assert not row.btn_remove.isEnabled()
    assert not row.combo_backend.isEnabled()

    row._on_cancel_convert_clicked()
    assert cancelled == ["upscale-realesr-animevideov3"]

    row.set_converting(False)
    assert row.conv_bar.isHidden()
    assert row.btn_convert.isEnabled()
    assert row.btn_remove.isEnabled()
    assert row.combo_backend.isEnabled()

    row.show_convert_error("ONNX conversion failed.\nDetail")
    assert not row.conv_status.isHidden()
    assert "#e74c3c" in row.conv_status.styleSheet()

    row.show_convert_cancelled()
    assert not row.conv_status.isHidden()


def _wait_tab_build(qapp, tab, max_iter=300):
    """Procesa eventos hasta que la construcción progresiva del tab termina.

    La construcción de EnginesTab va por chunks con QTimer (15 ms). En el
    entorno offscreen, tras decenas de tests, ``QTest.qWait`` puede reventar
    nativamente procesando la gran cantidad de widgets; un bucle de
    ``processEvents`` + ``time.sleep`` es más robusto y suficiente para
    avanzar los timers."""
    for _ in range(max_iter):
        qapp.processEvents()
        if not tab.is_building():
            return True
        time.sleep(0.01)
    return not tab.is_building()


def test_engines_tab_conversion_state_survives_repopulate(qapp, isolated_engines_state):
    """El progreso de conversión en la fila no se pierde al repoblar la
    pestaña (repintado del catálogo a mitad de conversión)."""
    import src.ai.engines_state as es

    tmp = isolated_engines_state
    d = os.path.join(tmp, "models", "Upscale", "realesr-animevideov3")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "realesr-animevideov3.pth"), "w") as f:
        f.write("x")
    es.mark_installed("upscale-realesr-animevideov3", install_path=d)

    from src.ui.engines_tab import EnginesTab

    # No se muestra la ventana: en offscreen, mostrar un árbol de ~28 filas
    # tras decenas de tests previos provoca un access violation nativo al
    # procesar eventos (la lógica que se prueba no requiere visibilidad).
    tab = EnginesTab()
    try:
        assert _wait_tab_build(qapp, tab)
        eid = "upscale-realesr-animevideov3"
        assert eid in tab._rows_by_id

        tab.set_engine_converting(eid, True, progress=10, status="Buscando los pesos...")
        row = tab._rows_by_id[eid]
        assert not row.conv_bar.isHidden()
        assert row.conv_bar.value() == 10
        assert not row.btn_convert.isEnabled()

        # Un repopulate NO debe perder el estado de conversión.
        tab.repopulate()
        assert _wait_tab_build(qapp, tab)
        new_row = tab._rows_by_id[eid]
        assert new_row is not row
        assert not new_row.conv_bar.isHidden()
        assert new_row.conv_status.text() == "Buscando los pesos..."
        assert not new_row.btn_convert.isEnabled()

        tab.set_engine_converting(eid, False)
        assert new_row.conv_bar.isHidden()
        assert tab._converting_id is None
        assert new_row.btn_convert.isEnabled()

        # Error inline persistente (sin diálogo modal).
        tab.set_engine_converting(eid, True)
        tab.set_engine_converting(eid, False)
        tab.show_engine_convert_error(eid, "ONNX conversion failed.")
        assert not tab._rows_by_id[eid].conv_status.isHidden()
        assert "#e74c3c" in tab._rows_by_id[eid].conv_status.styleSheet()
    finally:
        tab.setParent(None)
        tab.deleteLater()
        qapp.processEvents()


def test_friendly_convert_status_translates_worker_phases():
    from src.ui.dependencies_dialog import _friendly_convert_status

    assert _friendly_convert_status("Locating model weights...") == "Buscando los pesos del modelo..."
    # La conversión corre en el host de IA (torch ya no se carga en la GUI).
    assert _friendly_convert_status(
        "Converting to ONNX in the AI host (torch.onnx.export)..."
    ) == "Convirtiendo a ONNX en el host de IA (torch.onnx.export)..."
    assert _friendly_convert_status("export complete") == "Conversión completada."
    assert _friendly_convert_status("anything else") == "anything else"
    assert _friendly_convert_status("") == ""


# ---------------------------------------------------------------------------
# 15. Benchmarks por backend (ms/frame ONNX vs PyTorch) en el selector
# ---------------------------------------------------------------------------


def test_backend_benchmark_roundtrip_and_active_selection(isolated_engines_state):
    """Los benchmarks se guardan por backend; get_benchmark devuelve la
    medición del backend ACTIVO (torch forzado -> PyTorch, si no -> ONNX)."""
    import src.ai.engines_state as es

    eid = "upscale-realesr-animevideov3"
    onnx_b = {"ms_per_frame": 12.3, "fps": 81.3, "device": "cuda"}
    torch_b = {"ms_per_frame": 15.1, "fps": 66.2, "device": "cuda"}

    assert es.get_backend_benchmarks(eid) == {"onnx": None, "torch": None}
    assert es.set_backend_benchmark(eid, "onnx", onnx_b) is True
    assert es.set_backend_benchmark(eid, "torch", torch_b) is True

    got = es.get_backend_benchmarks(eid)
    assert got["onnx"]["ms_per_frame"] == 12.3
    assert got["torch"]["ms_per_frame"] == 15.1

    # Backend activo: auto con ambos medidos -> el más rápido (aquí ONNX
    # 12.3 < torch 15.1); torch/torch; onnxruntime -> onnx.
    es.set_backend(eid, "auto")
    assert es.get_benchmark(eid)["ms_per_frame"] == 12.3
    es.set_backend(eid, "torch")
    assert es.get_benchmark(eid)["ms_per_frame"] == 15.1
    es.set_backend(eid, "onnxruntime")
    assert es.get_benchmark(eid)["ms_per_frame"] == 12.3
    es.set_backend(eid, "auto")

    # Borrar un backend; el otro sobrevive.
    assert es.set_backend_benchmark(eid, "torch", None) is True
    assert es.get_backend_benchmarks(eid) == {"onnx": onnx_b, "torch": None}

    # Borrar el último -> la entrada completa desaparece.
    assert es.set_backend_benchmark(eid, "onnx", None) is True
    assert es.get_backend_benchmarks(eid) == {"onnx": None, "torch": None}


def test_benchmark_legacy_flat_entry_still_readable(isolated_engines_state):
    """Entradas planas legacy (un solo dict sin backend) siguen leyéndose."""
    import src.ai.engines_state as es

    eid = "upscale-realesr-animevideov3"
    flat = {"ms_per_frame": 20.0, "fps": 50.0, "device": "cpu"}
    assert es.set_benchmark(eid, flat) is True
    assert es.get_benchmark(eid)["ms_per_frame"] == 20.0
    assert es.get_backend_benchmarks(eid) == {"onnx": None, "torch": None}
    es.clear_benchmark(eid)
    assert es.get_benchmark(eid) is None


def test_benchmark_backend_returns_none_without_weights(tmp_path, monkeypatch):
    """Sin pesos medibles, benchmark_backend devuelve None sin escribir."""
    import src.ai.benchmark as bm

    assert bm.benchmark_backend("upscale-realesr-animevideov3", "onnx",
                                target_dir=str(tmp_path), use_cache=False) is None
    assert bm.benchmark_backend("upscale-realesr-animevideov3", "torch",
                                target_dir=str(tmp_path), use_cache=False) is None
    assert bm.benchmark_backend("upscale-realesr-animevideov3", "banana",
                                target_dir=str(tmp_path), use_cache=False) is None


def test_resolve_backend_auto_picks_fastest_measured(isolated_engines_state):
    """'auto' elige el backend más rápido medido cuando hay benchmarks de
    ambos; sin comparación devuelve 'auto' (heurística clásica del render)."""
    import src.ai.engines_state as es

    eid = "upscale-realesr-animevideov3"
    onnx_b = {"ms_per_frame": 12.3, "device": "cuda"}
    torch_b = {"ms_per_frame": 15.1, "device": "cuda"}

    # Sin benchmarks -> "auto": el render conserva la heurística clásica.
    assert es.resolve_backend(eid) == "auto"

    # Solo un backend medido -> "auto": no hay comparación posible.
    es.set_backend_benchmark(eid, "onnx", onnx_b)
    assert es.resolve_backend(eid) == "auto"

    # Ambos medidos: ONNX más rápido -> onnxruntime.
    es.set_backend_benchmark(eid, "torch", torch_b)
    assert es.resolve_backend(eid) == "onnxruntime"

    # Torch más rápido -> torch (y get_benchmark sigue al backend resuelto).
    es.set_backend_benchmark(eid, "torch", {"ms_per_frame": 8.0, "device": "cuda"})
    assert es.resolve_backend(eid) == "torch"
    assert es.get_benchmark(eid)["ms_per_frame"] == 8.0

    # Empate -> onnxruntime (criterio del selector: default histórico ONNX).
    es.set_backend_benchmark(eid, "torch", {"ms_per_frame": 12.3, "device": "cuda"})
    assert es.resolve_backend(eid) == "onnxruntime"

    # La preferencia explícita manda sobre los benchmarks.
    es.set_backend(eid, "torch")
    assert es.resolve_backend(eid) == "torch"
    es.set_backend(eid, "onnxruntime")
    assert es.resolve_backend(eid) == "onnxruntime"
    es.set_backend(eid, "auto")
    assert es.resolve_backend(eid) == "onnxruntime"  # vuelve a medir el más rápido


def test_recommended_backend_logic():
    from src.ui.engine_row import EngineRow

    assert EngineRow._recommended_backend(None, None) is None
    assert EngineRow._recommended_backend({"ms_per_frame": 12.3}, None) == "onnx"
    assert EngineRow._recommended_backend(None, {"ms_per_frame": 15.1}) == "torch"
    assert EngineRow._recommended_backend(
        {"ms_per_frame": 12.3}, {"ms_per_frame": 15.1}) == "onnx"
    assert EngineRow._recommended_backend(
        {"ms_per_frame": 20.0}, {"ms_per_frame": 11.5}) == "torch"
    # Empate -> ONNX (backend por defecto con .onnx).
    assert EngineRow._recommended_backend(
        {"ms_per_frame": 10.0}, {"ms_per_frame": 10.0}) == "onnx"


def test_engine_row_backend_selector_shows_benchmarks(qapp):
    """El selector muestra ms/frame medidos y la sugerencia del más rápido
    con botón 'Usar' que emite backend_changed."""
    from src.ui.engine_row import EngineRow

    eng = _engine_row_dict()
    eng["benchmarks"] = {
        "onnx": {"ms_per_frame": 12.3},
        "torch": {"ms_per_frame": 15.1},
    }
    row = EngineRow(eng)
    labels = [row.combo_backend.itemText(i) for i in range(row.combo_backend.count())]
    assert "PyTorch — 15.1 ms/f" in labels
    assert "ONNX Runtime — 12.3 ms/f" in labels

    assert not row.lbl_backend_suggest.isHidden()
    assert "ONNX Runtime" in row.lbl_backend_suggest.text()
    assert "12.3 ms/f" in row.lbl_backend_suggest.text()
    assert not row.btn_use_recommended.isHidden()
    assert row.btn_use_recommended.isEnabled()
    assert row._recommended == "onnx"

    got = []
    row.backend_changed.connect(lambda eid, b: got.append((eid, b)))
    row._on_use_recommended()
    assert got == [("upscale-realesr-animevideov3", "onnx")]

    # Sin datos: sin sugerencia y sin ms/f en los items.
    row3 = EngineRow(_engine_row_dict())
    assert row3.lbl_backend_suggest.isHidden()
    labels3 = [row3.combo_backend.itemText(i) for i in range(row3.combo_backend.count())]
    assert labels3 == ["Auto", "PyTorch", "ONNX Runtime"]

    # Solo un backend medido: sin sugerencia (no comparable), item con ms/f.
    eng4 = _engine_row_dict()
    eng4["benchmarks"] = {"onnx": {"ms_per_frame": 9.0}, "torch": None}
    row4 = EngineRow(eng4)
    assert row4.lbl_backend_suggest.isHidden()
    assert "ONNX Runtime — 9.0 ms/f" in [
        row4.combo_backend.itemText(i) for i in range(row4.combo_backend.count())
    ]


# ==--------------------------------------------------------------------==
# P0: render stability contracts
# ==--------------------------------------------------------------------==


def test_process_supervisor_stops_registered_children():
    from src.ffmpeg.process_supervisor import ProcessSupervisor

    class FakeProcess:
        pid = 999999999

        def __init__(self):
            self.returncode = None
            self.terminated = False
            self.killed = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.killed = True
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    proc = FakeProcess()
    supervisor = ProcessSupervisor()
    supervisor.register(proc, "encoder")
    assert supervisor.stop_all(grace_seconds=0.01, kill_seconds=0.01) == []
    assert proc.terminated is True
    assert proc.poll() is not None


def test_render_preflight_rejects_bad_trim_and_accepts_valid_input(tmp_path, monkeypatch):
    import src.processing.pipeline as pipeline

    ffmpeg = tmp_path / "ffmpeg"
    source = tmp_path / "input.mp4"
    ffmpeg.write_bytes(b"binary")
    source.write_bytes(b"video")
    monkeypatch.setattr(
        pipeline, "health_check_ffmpeg",
        lambda *args, **kwargs: (True, "6.0", None),
    )
    monkeypatch.setattr(
        pipeline, "get_video_info",
        lambda *args, **kwargs: {
            "width": "640", "height": "360", "duration": "10", "r_frame_rate": "30/1",
        },
    )
    settings = {"codec": "libx264", "format": "mp4", "start_time": "8", "end_time": "4"}
    errors = pipeline.validate_render_preflight(
        str(ffmpeg), str(source), str(tmp_path / "out.mp4"), settings,
    )
    assert any("Trim end" in error for error in errors)

    settings["end_time"] = "9"
    assert pipeline.validate_render_preflight(
        str(ffmpeg), str(source), str(tmp_path / "out.mp4"), settings,
    ) == []


def test_task_queue_enforces_render_state_transitions_and_recovery(tmp_path, monkeypatch):
    import src.task_queue as queue

    monkeypatch.setattr(queue, "_path", lambda: str(tmp_path / "queue.json"))
    queue_id = queue.enqueue(
        name="clip.mp4", input_path="/tmp/input.mp4", output_path="/tmp/output.mp4",
        settings={"codec": "libx264"},
    )
    assert queue.set_status(queue_id, "done") is False
    for state in ("validating", "preparing", "running", "muxing", "publishing", "done"):
        assert queue.set_status(queue_id, state) is True
    item = queue.get_item(queue_id)
    assert item["status"] == "done"
    assert len(item["state_history"]) == 6

    interrupted = queue.enqueue(
        name="interrupted.mp4", input_path="/tmp/input2.mp4", output_path="/tmp/output2.mp4",
        settings={},
    )
    assert queue.set_status(interrupted, "running") is True
    assert queue.recover_interrupted() == 1
    recovered = queue.get_item(interrupted)
    assert recovered["status"] == "queued"
    assert recovered["recovery_count"] == 1


def test_ai_chain_contract_catches_bad_engine_output():
    """A node that returns RGB/gray or changes resolution without being an
    upscaler must be flagged by the chain contract probe."""
    import numpy as np
    from src.processing.pipeline import validate_ai_chain_contract

    class _Good:
        engine_id = "good-upscaler"
        _mode = "upscale"

        def get_scale_factor(self):
            return 2

        def process_frame(self, frame):
            return np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1)

    class _BadChannels:
        engine_id = "rgb-returner"
        _mode = "upscale"

        def get_scale_factor(self):
            return 1

        def process_frame(self, frame):
            return np.zeros((64, 64, 3), dtype=np.uint8)  # RGB-shaped is fine...

    class _Gray:
        engine_id = "gray-returner"
        _mode = "upscale"

        def get_scale_factor(self):
            return 1

        def process_frame(self, frame):
            return np.zeros((64, 64), dtype=np.uint8)  # H,W only -> violation

    # Valid chain passes.
    assert validate_ai_chain_contract([_Good()], 64, 64) is True
    # A gray (2D) frame violates the BGR (H, W, 3) contract.
    with pytest.raises(RuntimeError, match=r"BGR \(H, W, 3\)"):
        validate_ai_chain_contract([_BadChannels(), _Gray()], 64, 64)


def test_ai_chain_contract_allows_upscalers_but_rejects_shape_change(tmp_path, monkeypatch):
    """Upscalers may change H/W; a non-upscaler that changes resolution
    (e.g. a broken denoiser) violates the contract."""
    import numpy as np
    from src.processing.pipeline import validate_ai_chain_contract

    class _Denoise:
        engine_id = "denoise"
        _mode = "upscale"

        def get_scale_factor(self):
            return 1

        def process_frame(self, frame):
            return np.zeros((32, 32, 3), dtype=np.uint8)  # silently halves size

    # The first step halves the probe from 64x64 to 32x32; the second
    # step feeds on that smaller frame, so no shape mismatch is flagged
    # between steps. But a lone denoiser must NOT change resolution.
    with pytest.raises(RuntimeError, match="without being an upscaler"):
        validate_ai_chain_contract([_Denoise()], 64, 64)


def test_task_history_recovers_interrupted_tasks(tmp_path, monkeypatch):
    """A task left 'running' by a crash is marked interrupted at startup."""
    import src.task_history as th

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    th.start_task("crash-1", "video.mp4")
    assert th.get_task("crash-1")["status"] == "running"

    assert th.recover_interrupted_tasks() == 1
    t = th.get_task("crash-1")
    assert t["status"] == "interrupted"
    assert t["finished_at"] is not None
    # Already-finished tasks are untouched.
    assert th.recover_interrupted_tasks() == 0


def test_cleanup_stale_staging_removes_old_temp_files(tmp_path, monkeypatch):
    """Abandoned .drag-audio-* / .draggy-render-* temp files older than the
    threshold are removed; recent ones are kept."""
    import time as _time
    import src.processing.pipeline as pipeline

    old_file = tmp_path / ".draggy-render-old.mp4"
    fresh_file = tmp_path / ".draggy-render-fresh.mp4"
    old_file.write_bytes(b"x")
    fresh_file.write_bytes(b"x")
    old = _time.time() - 7200
    os.utime(old_file, (old, old))

    monkeypatch.setattr(
        pipeline, "tempfile",
        type("FakeTemp", (), {"gettempdir": staticmethod(lambda: str(tmp_path))})(),
    )
    assert pipeline.cleanup_stale_staging(older_than_seconds=3600) == 1
    assert not old_file.exists()
    assert fresh_file.exists()


def test_selftest_reports_qt_platform_failure(tmp_path, monkeypatch):
    """run_selftest returns 1 and writes the failure to selftest.log when Qt
    cannot create a QApplication (nonexistent QPA backend).

    With a genuinely nonexistent QT_QPA_PLATFORM, Qt calls qFatal/abort and
    kills the process before Python can raise, so this test simulates the
    failure at the exact point Qt would abort - the QApplication constructor
    - while the environment still points at a nonexistent backend.
    """
    import main as main_module
    import PySide6.QtWidgets as QtWidgets

    monkeypatch.setenv("QT_QPA_PLATFORM", "bogus_platform")
    # Keep the test hermetic: never touch the real bin/ tree.
    monkeypatch.setattr("src.config.ensure_runtime_dirs", lambda: None)
    monkeypatch.setattr("src.config.get_logs_dir", lambda: str(tmp_path))

    class _NoQApp:
        @staticmethod
        def instance():
            return None

        def __init__(self, *args, **kwargs):
            raise RuntimeError("no Qt platform plugin could be initialized")

    monkeypatch.setattr(QtWidgets, "QApplication", _NoQApp)

    rc = main_module.run_selftest()

    assert rc == 1
    log = (tmp_path / "selftest.log").read_text(encoding="utf-8")
    assert "FAIL QApplication offscreen" in log
    assert "SELFTEST FAIL" in log


def test_selftest_passes_with_working_qt(tmp_path, monkeypatch):
    """run_selftest reports the offscreen QApplication check as OK and
    returns 0 when Qt can create a real widget (qapp fixture provided).
    """
    import main as main_module

    monkeypatch.setattr("src.config.ensure_runtime_dirs", lambda: None)
    monkeypatch.setattr("src.config.get_logs_dir", lambda: str(tmp_path))

    rc = main_module.run_selftest()

    assert rc == 0
    log = (tmp_path / "selftest.log").read_text(encoding="utf-8")
    assert "OK   QApplication offscreen" in log
    assert "OK   MainWindow offscreen" in log
    assert "OK   DependenciesDialog offscreen" in log
    assert "SELFTEST PASS" in log


def _heavy_runtime_keys():
    """Claves de ``sys.modules`` de los runtimes pesados (torch/onnxruntime)."""
    return {
        key for key in sys.modules
        if key == "torch" or key.startswith("torch.")
        or key == "onnxruntime" or key.startswith("onnxruntime.")
    }


def test_selftest_heavy_guard_validates_store_without_inprocess_import(main_module):
    """El guard del selftest recorre la detección con un store POBLADO y sin
    importar el runtime en este proceso: es la regresión que tumbaba el EXE
    instalado (0xc0000005 en python313.dll al validar torch dentro de la GUI).
    """
    before = set(sys.modules)
    lines = []

    ok = main_module._selftest_heavy_runtime_guard(lines.append, check_real_store=False)

    log = "\n".join(lines)
    assert ok is True, log
    assert "OK   guard torch (store de prueba): sin import in-process" in log
    assert "OK   guard onnxruntime (store de prueba): sin import in-process" in log
    added = _heavy_runtime_keys() - {
        key for key in before
        if key == "torch" or key.startswith("torch.")
        or key == "onnxruntime" or key.startswith("onnxruntime.")
    }
    assert added == set(), f"el guard importó runtimes en este proceso: {added}"
    # El store de prueba no se queda pegado en sys.path.
    assert not [p for p in sys.path if "draggy-guard-" in p]


def test_selftest_heavy_guard_fails_when_runtime_is_imported_in_process(
    main_module, monkeypatch
):
    """Si la detección vuelve a importar el runtime DENTRO de la app (el bug
    original), el guard lo denuncia y el selftest falla: el CI no puede
    empaquetar esa regresión."""
    import src.runtimes.manager as rm

    def _import_in_process(module_name):
        import importlib

        # Exactamente lo que hacía ``_can_import``: traer el runtime al
        # proceso (y con él sus DLL nativas) en lugar de sondear en limpio.
        importlib.import_module(module_name)
        return True, ""

    monkeypatch.setattr(rm, "_subprocess_import_ok", _import_in_process)
    monkeypatch.setattr(rm, "_subprocess_caps", lambda name: ("cuda",))

    saved = {key: sys.modules[key] for key in _heavy_runtime_keys()}
    for key in list(saved):
        del sys.modules[key]
    lines = []
    try:
        ok = main_module._selftest_heavy_runtime_guard(
            lines.append, check_real_store=False
        )
    finally:
        for key in _heavy_runtime_keys():
            del sys.modules[key]
        sys.modules.update(saved)

    log = "\n".join(lines)
    assert ok is False
    assert "FAIL guard torch (store de prueba): se importó en ESTE proceso" in log


def test_selftest_heavy_guard_checks_real_store_only_in_the_bundle(main_module, monkeypatch):
    """La comprobación contra el store real es la del EXE congelado (el
    escenario del fallo); en modo fuente solo corre el store de prueba."""
    import src.runtimes.manager as rm

    labels = []
    monkeypatch.setattr(rm, "_can_probe_subprocess", lambda: True)
    monkeypatch.setattr(
        main_module,
        "_heavy_guard_check",
        lambda report, manager, name, label, optional=False: labels.append(label) or True,
    )

    assert main_module._selftest_heavy_runtime_guard(lambda line: None) is True
    assert set(labels) == {"store de prueba"}


def test_selftest_heavy_guard_skips_real_store_without_runtime(
    main_module, monkeypatch, tmp_path
):
    """En el EXE, un store real sin el runtime no es un fallo del selftest:
    se reporta SKIP y la app ofrecerá instalarlo."""
    import src.runtimes.manager as rm

    real_store = tmp_path / "ai_modules"
    real_store.mkdir()
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", str(real_store))

    lines = []
    ok = main_module._selftest_heavy_runtime_guard(lines.append, check_real_store=True)

    log = "\n".join(lines)
    assert ok is True, log
    assert "SKIP guard torch (store real): runtime no instalado" in log
    assert "SKIP guard onnxruntime (store real): runtime no instalado" in log


def test_selftest_heavy_guard_warns_about_broken_real_store(
    main_module, monkeypatch, tmp_path
):
    """Un store real con el paquete pero que no importa se avisa (WARN) sin
    tumbar el selftest: la app lo mostrará como no instalado y ofrecerá
    reinstalarlo. Lo que NUNCA puede pasar es que se importe aquí."""
    import src.runtimes.manager as rm

    real_store = tmp_path / "ai_modules"
    (real_store / "torch").mkdir(parents=True)
    (real_store / "torch" / "__init__.py").write_text(
        "raise RuntimeError('store corrupto en el test')\n", encoding="utf-8"
    )
    monkeypatch.setattr(rm, "RUNTIME_MODULES_DIR", str(real_store))

    before = _heavy_runtime_keys()
    lines = []
    ok = main_module._selftest_heavy_runtime_guard(lines.append, check_real_store=True)

    log = "\n".join(lines)
    assert ok is True, log
    assert "WARN guard torch (store real): el store no valida el paquete" in log
    added = _heavy_runtime_keys() - before
    assert added == set(), f"el guard importó runtimes en este proceso: {added}"


def test_selftest_fails_when_heavy_runtime_guard_fails(main_module, monkeypatch, tmp_path):
    """El guard es un gate real: si la detección importa un runtime pesado en
    el proceso, el selftest devuelve 1 y el CI no empaqueta el instalador."""
    monkeypatch.setattr("src.config.ensure_runtime_dirs", lambda: None)
    monkeypatch.setattr("src.config.get_logs_dir", lambda: str(tmp_path))
    monkeypatch.setattr(
        main_module,
        "_selftest_heavy_runtime_guard",
        lambda report, check_real_store=None: False,
    )

    rc = main_module.run_selftest()

    assert rc == 1
    log = (tmp_path / "selftest.log").read_text(encoding="utf-8")
    assert "SELFTEST FAIL" in log


def test_main_window_offscreen_reports_failure(qapp, monkeypatch):
    """check_main_window_offscreen returns (False, reason) without raising
    when the MainWindow constructor fails."""
    import src.qt_check as qt_check
    import src.ui.main_window as main_window_module

    class _Boom:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("widget layout exploded")

    monkeypatch.setattr(main_window_module, "MainWindow", _Boom)

    ok, detail = qt_check.check_main_window_offscreen()

    assert ok is False
    assert "widget layout exploded" in detail


def test_dependencies_dialog_offscreen_reports_failure(qapp, monkeypatch):
    """check_dependencies_dialog_offscreen returns (False, reason) without
    raising when the DependenciesDialog constructor fails."""
    import src.qt_check as qt_check
    import src.ui.dependencies_dialog as dd_module

    class _Boom:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("dialog layout exploded")

    monkeypatch.setattr(dd_module, "DependenciesDialog", _Boom)

    ok, detail = qt_check.check_dependencies_dialog_offscreen()

    assert ok is False
    assert "dialog layout exploded" in detail


def test_run_ui_checks_all_ok(qapp):
    """run_ui_checks ejecuta las tres validaciones en orden y las reporta
    todas como 'ok' cuando Qt y las dos pantallas construyen bien."""
    import src.qt_check as qt_check

    results = qt_check.run_ui_checks()

    assert [name for name, _, _ in results] == [
        "QApplication offscreen",
        "MainWindow offscreen",
        "DependenciesDialog offscreen",
    ]
    assert all(status == "ok" for _, status, _ in results), results


def test_run_ui_checks_skips_windows_when_qapp_fails(monkeypatch):
    """Si la QApplication falla, los checks de ventanas se marcan 'skip' y
    NO se ejecutan: construirlas sin app base no aporta información."""
    import src.qt_check as qt_check

    def _qapp_boom():
        return False, "no Qt platform plugin"

    def _never_called():
        raise AssertionError("no debería ejecutarse sin QApplication")

    monkeypatch.setattr(qt_check, "check_qapplication_offscreen", _qapp_boom)
    monkeypatch.setattr(qt_check, "check_main_window_offscreen", _never_called)
    monkeypatch.setattr(qt_check, "check_dependencies_dialog_offscreen", _never_called)

    results = qt_check.run_ui_checks()

    assert results == [
        ("QApplication offscreen", "fail", "no Qt platform plugin"),
        ("MainWindow offscreen", "skip", "sin QApplication válida"),
        ("DependenciesDialog offscreen", "skip", "sin QApplication válida"),
    ]


# Se mantienen AMBAS pruebas de capture_screenshots a propósito, porque
# cubren dos capas distintas del pre-flight:
#
# 1. test_capture_screenshots_main_returns_1_and_no_pngs_on_broken_main_window
#    (en proceso): valida el CONTRATO de run_ui_checks dentro de main()
#    parcheando el check directamente. Rápida y determinista, sin entorno.
# 2. test_capture_screenshots_preflight_rejects_broken_main_window
#    (subproceso): replica EXACTAMENTE el paso del smoke job de CI (misma
#    variable DRAGGY_TEST_BROKEN_MAIN_WINDOW, mismo comando, mismo rc). Es
#    la única que valida que el nombre de la variable del workflow sigue
#    cableado al hook de src/qt_check.py: si alguien renombra la variable
#    en un sitio sin el otro, solo esta prueba (o el propio CI) lo detecta.
#
# Sustituir 2 por 1 ahorraría ~6s de una suite de ~200s (3%) y perdería la
# cobertura del cableado env-var -> hook, así que se mantienen ambas. El
# fixture compartido es session-scoped, así que la carga del módulo solo
# ocurre una vez.
def test_capture_screenshots_preflight_rejects_broken_main_window(
    tmp_path, capture_screenshots_module
):
    """capture_screenshots.py con una MainWindow rota (el hook que usa el
    smoke job de CI) debe fallar con exit 1 y mensaje claro ANTES de
    generar ningún PNG - el pre-flight sigue siendo el gate de captura.
    """
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["DRAGGY_TEST_BROKEN_MAIN_WINDOW"] = "1"
    out_dir = os.path.join(str(tmp_path), "out")

    proc = subprocess.run(
        [sys.executable, capture_screenshots_module.__file__, out_dir],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert (
        "ERROR: MainWindow offscreen check failed: simulated failure (smoke test)"
        in proc.stderr
    )
    assert os.path.isdir(out_dir)
    assert not [f for f in os.listdir(out_dir) if f.endswith(".png")]


def test_capture_screenshots_main_returns_1_and_no_pngs_on_broken_main_window(
    tmp_path, monkeypatch, capsys, qapp, capture_screenshots_module
):
    """capture_screenshots.main() con una MainWindow rota (el check real de
    qt_check devuelve fail) debe devolver 1, imprimir el error del pre-flight
    y NO escribir ningún PNG - cubre el contrato de run_ui_checks dentro del
    propio script, sin depender del hook de entorno del CI.
    """
    mod = capture_screenshots_module

    # La MainWindow está rota: el check que run_ui_checks ejecuta en segundo
    # lugar falla (igual que el hook del CI, pero parcheando la función real
    # de qt_check en vez de la variable de entorno).
    monkeypatch.setattr(
        "src.qt_check.check_main_window_offscreen",
        lambda: (False, "widget layout exploded"),
    )
    out_dir = str(tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["capture_screenshots.py", out_dir])

    rc = mod.main()
    err = capsys.readouterr().err

    assert rc == 1
    assert "ERROR: MainWindow offscreen check failed: widget layout exploded" in err
    assert os.path.isdir(out_dir)
    assert not [f for f in os.listdir(out_dir) if f.endswith(".png")]


def test_capture_screenshots_main_success_writes_expected_pngs(
    tmp_path, monkeypatch, capsys, qapp, capture_screenshots_module
):
    """Caso de éxito de capture_screenshots.main(): con los tres checks OK,
    devuelve 0 y escribe EXACTAMENTE los dos PNG esperados (workflow y
    engines), ambos con cabecera PNG real - no vacíos ni basura.
    """
    mod = capture_screenshots_module

    out_dir = str(tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["capture_screenshots.py", out_dir])

    rc = mod.main()
    capsys.readouterr()  # descartar posibles avisos de Qt en stderr

    assert rc == 0
    files = sorted(os.listdir(out_dir))
    assert files == [
        "DraggyEncoder-screenshot-engines.png",
        "DraggyEncoder-screenshot-workflow.png",
    ]
    png_magic = b"\x89PNG\r\n\x1a\n"
    contents = {}
    for name in files:
        path = os.path.join(out_dir, name)
        with open(path, "rb") as fh:
            contents[name] = fh.read()
        assert len(contents[name]) > 0
        assert contents[name][:8] == png_magic

    # Capturan pantallas distintas (workflow vs engines), no solo que ambos
    # archivos existan: el contenido de los dos PNG debe diferir.
    assert (
        contents["DraggyEncoder-screenshot-workflow.png"]
        != contents["DraggyEncoder-screenshot-engines.png"]
    )


def test_get_audio_streams_parses_track_metadata(tmp_path, monkeypatch):
    """FFprobe audio ordinals are exposed with language/title metadata."""
    import json
    import types
    import src.ffmpeg.runner as runner

    ffprobe = tmp_path / "ffprobe.exe"
    video = tmp_path / "multi.mkv"
    ffprobe.write_bytes(b"probe")
    video.write_bytes(b"video")
    payload = {
        "streams": [
            {
                "index": 1,
                "codec_name": "aac",
                "channels": 2,
                "tags": {"language": "eng", "title": "English"},
            },
            {
                "index": 3,
                "codec_name": "opus",
                "channels": 6,
                "channel_layout": "5.1",
                "tags": {"language": "spa", "title": "Español"},
            },
        ]
    }

    monkeypatch.setattr(runner, "get_ffprobe_path", lambda: str(ffprobe))
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(
            returncode=0, stdout=json.dumps(payload), stderr=""
        ),
    )

    tracks = runner.get_audio_streams("ffmpeg", str(video))
    assert [track["audio_index"] for track in tracks] == [0, 1]
    assert tracks[1]["index"] == 3
    assert tracks[1]["language"] == "spa"
    assert tracks[1]["title"] == "Español"
    assert tracks[1]["codec_name"] == "opus"


def test_build_args_maps_selected_audio_track():
    """The selected MKV audio ordinal, not implicit stream 0, reaches FFmpeg."""
    from src.ffmpeg.runner import build_args

    args = build_args("/in.mkv", "/out.mp4", {
        "codec": "libx264",
        "bitrate": 1500,
        "audio": "aac",
        "audio_stream_index": 2,
        "format": "mp4",
    })
    assert "-map" in args
    assert args[args.index("-map") + 1] == "0:v:0"
    audio_map_pos = args.index("-map", args.index("-map") + 1)
    assert args[audio_map_pos + 1] == "0:a:2?"

    # -1 conserva TODAS las pistas (``-map 0:a?``).
    keep_all = build_args("/in.mkv", "/out.mp4", {
        "codec": "libx264", "bitrate": 1500, "audio": "copy",
        "audio_stream_index": -1, "format": "mp4",
    })
    assert "0:a?" in keep_all
    assert "0:a:0?" not in keep_all

    noaudio = build_args("/in.mkv", "/out.mp4", {
        "codec": "libx264", "bitrate": 1500, "audio": "noaudio",
    })
    assert "0:a:" not in " ".join(noaudio)


def test_build_args_writes_the_renamed_audio_titles():
    """The names typed after importing reach the output stream metadata."""
    from src.ffmpeg.runner import build_args

    keep_all = build_args("/in.mkv", "/out.mkv", {
        "codec": "libx264", "bitrate": 1500, "audio": "copy",
        "audio_stream_index": -1, "format": "mkv",
        "audio_track_titles": ["English", "", "Commentary"],
    })
    assert keep_all[keep_all.index("title=English") - 1] == "-metadata:s:a:0"
    assert keep_all[keep_all.index("title=Commentary") - 1] == "-metadata:s:a:2"
    assert "-metadata:s:a:1" not in keep_all

    one = build_args("/in.mkv", "/out.mp4", {
        "codec": "libx264", "bitrate": 1500, "audio": "copy",
        "audio_stream_index": 2, "format": "mp4",
        "audio_track_titles": ["English", "", "Commentary"],
    })
    assert one[one.index("title=Commentary") - 1] == "-metadata:s:a:0"
    assert one[one.index("handler_name=Commentary") - 1] == "-metadata:s:a:0"
    assert "-metadata:s:a:1" not in one


def _mp4_box(kind, payload):
    import struct

    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _mp4_audio_trak(title, offsets=None):
    """Un trak de audio mínimo, con el ``titl`` que escribe FFmpeg ahora."""
    hdlr = _mp4_box(b"hdlr", b"\x00\x00\x00\x00" + b"\x00\x00\x00\x00" + b"soun" + b"\x00" * 12)
    stbl = b""
    if offsets is not None:
        import struct

        payload = b"\x00\x00\x00\x00" + struct.pack(">I", len(offsets))
        payload += b"".join(struct.pack(">I", value) for value in offsets)
        stbl = _mp4_box(b"stbl", _mp4_box(b"stco", payload))
    udta = _mp4_box(b"udta", _mp4_box(b"titl", b"\x00\x00\x00\x00\x55\xc4" + title.encode() + b"\x00"))
    return _mp4_box(b"trak", _mp4_box(b"mdia", hdlr + stbl) + udta)


def _mp4_track_names(path):
    """Nombres ``udta/name`` de cada pista de audio, en orden."""
    from src.ffmpeg import track_names

    data = path.read_bytes()
    moov = next(b for b in track_names._iter(data, 0, len(data)) if b[0] == b"moov")
    names = []
    for kind, pos, size, header in track_names._iter(data, moov[1] + 8, moov[1] + moov[2]):
        if kind != b"trak":
            continue
        trak = data[pos:pos + size]
        for inner_kind, inner_pos, inner_size, inner_header in track_names._iter(trak, 8, len(trak)):
            if inner_kind != b"udta":
                continue
            for name_kind, name_pos, name_size, name_header in track_names._iter(
                trak, inner_pos + inner_header, inner_pos + inner_size
            ):
                if name_kind == b"name":
                    names.append(trak[name_pos + name_header:name_pos + name_size].decode())
    return names


def test_mp4_track_names_use_the_atom_vlc_reads(tmp_path):
    """El nombre va a ``udta/name``: VLC ignora ``titl`` y enseña el idioma."""
    from src.ffmpeg.track_names import write_audio_track_names

    path = tmp_path / "two_tracks.mp4"
    moov = _mp4_box(b"moov", _mp4_audio_trak("spanish") + _mp4_audio_trak("english"))
    path.write_bytes(_mp4_box(b"ftyp", b"isom\x00\x00\x02\x00") + _mp4_box(b"mdat", b"x" * 64) + moov)

    assert write_audio_track_names(str(path), ["spanish", "english"]) is True
    assert _mp4_track_names(path) == ["spanish", "english"]
    # El archivo sigue siendo cajas MP4 válidas (tamaños coherentes).
    from src.ffmpeg import track_names

    data = path.read_bytes()
    assert sum(size for _k, _p, size, _h in track_names._iter(data, 0, len(data))) == len(data)


def test_mp4_track_names_shift_chunk_offsets_when_moov_is_first(tmp_path):
    """Con ``moov`` delante, los ``stco`` se desplazan por el tamaño añadido."""
    import struct

    from src.ffmpeg import track_names

    path = tmp_path / "faststart.mp4"
    moov = _mp4_box(
        b"moov",
        _mp4_audio_trak("uno", offsets=[1000])
        + _mp4_audio_trak("dos", offsets=[2000]),
    )
    path.write_bytes(
        _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00")
        + moov
        + _mp4_box(b"mdat", b"x" * 64)
    )
    old_size = len(moov)

    assert track_names.write_audio_track_names(str(path), ["uno", "dos"]) is True
    data = path.read_bytes()
    new_moov = next(
        box for box in track_names._iter(data, 0, len(data)) if box[0] == b"moov"
    )
    delta = new_moov[2] - old_size
    assert delta > 0
    offsets = []
    for kind, pos, size, _header in track_names._iter(
        data, new_moov[1] + 8, new_moov[1] + new_moov[2]
    ):
        if kind != b"trak":
            continue
        trak = data[pos:pos + size]
        for inner_kind, inner_pos, inner_size, inner_header in track_names._iter(
            trak, 8, len(trak)
        ):
            if inner_kind != b"mdia":
                continue
            for stbl_kind, stbl_pos, stbl_size, stbl_header in track_names._iter(
                trak, inner_pos + inner_header, inner_pos + inner_size
            ):
                if stbl_kind != b"stbl":
                    continue
                for stco_kind, stco_pos, stco_size, stco_header in track_names._iter(
                    trak, stbl_pos + stbl_header, stbl_pos + stbl_size
                ):
                    if stco_kind == b"stco":
                        offsets.append(
                            struct.unpack_from(">I", trak, stco_pos + stco_header + 8)[0]
                        )
    assert offsets == [1000 + delta, 2000 + delta]


def test_join_mode_keeps_audio_boost_without_an_imported_video(qapp):
    """Una timeline Join sin vídeo importado conserva el Audio Boost."""
    from src.ui.settings_panel import SettingsPanel

    panel = SettingsPanel(hardware_info={})
    panel.show()
    panel.set_join_mode(True)
    editor = panel.audio_editor

    assert editor.isVisible()
    assert editor.track_list.count() == 1
    assert "Joined timeline audio" in editor.track_list.item(0).text()
    assert editor.boost_box.isEnabled()
    # La timeline exporta una pista mezclada: no hay nombre por pista ni
    # otras filas a las que copiar ajustes.
    assert not editor.name_edit.isEnabled()
    assert not editor.apply_all_button.isEnabled()
    assert panel.get_settings()["audio_boost"] is False

    editor.boost_box.setChecked(True)
    editor.gain_spin.setValue(-3.0)
    settings = panel.get_settings()
    assert settings["audio_boost"] is True
    assert len(settings["audio_track_settings"]) == 1
    track = settings["audio_track_settings"][0]
    assert track["boost"] is True
    assert track["gain_db"] == -3.0
    assert track["title"] == ""

    # Al salir del Join sin pistas reales, el editor se oculta y el boost
    # de la timeline no se queda pegado al siguiente render.
    panel.set_join_mode(False)
    assert editor.isVisible() is False
    assert panel.get_settings()["audio_boost"] is False


def test_parse_audio_stream_index():
    """parse_audio_stream_index normaliza None/válido/-1 e inválido."""
    from src.ffmpeg.runner import KEEP_ALL_AUDIO, parse_audio_stream_index

    assert parse_audio_stream_index(None) == 0
    assert parse_audio_stream_index(0) == 0
    assert parse_audio_stream_index(2) == 2
    assert parse_audio_stream_index("3") == 3
    assert parse_audio_stream_index(-1) == KEEP_ALL_AUDIO
    assert parse_audio_stream_index("-1") == KEEP_ALL_AUDIO
    assert parse_audio_stream_index("bogus") == 0


def test_settings_panel_exposes_selected_audio_track(qapp):
    """A detected multi-track file gets a selectable snapshot setting."""
    from src.ui.settings_panel import SettingsPanel

    panel = SettingsPanel(hardware_info={})
    panel.show()
    panel.set_audio_tracks([
        {"audio_index": 0, "codec_name": "aac", "language": "eng", "title": "English", "channels": 2},
        {"audio_index": 1, "codec_name": "opus", "language": "spa", "title": "Español", "channels": 6},
    ])
    assert panel.audio_track_combo.isVisible()
    # Ítem 0 = "Keep all audio tracks (2)"; luego las dos pistas.
    assert panel.audio_track_combo.count() == 3
    assert panel.audio_track_combo.itemData(0) == -1
    # Por defecto conserva TODAS las pistas.
    assert panel.get_settings()["audio_stream_index"] == -1
    # El editor de pistas trae una fila por pista, con su nombre actual.
    assert panel.audio_editor.isVisible()
    assert panel.audio_editor.track_list.count() == 2
    assert panel.get_settings()["audio_track_titles"] == ["English", "Español"]

    editor = panel.audio_editor
    editor.track_list.setCurrentRow(1)
    editor.name_edit.setText("Castellano")
    editor.name_edit.textEdited.emit("Castellano")
    assert panel.get_settings()["audio_track_titles"] == [
        "English", "Castellano",
    ]

    # El boost es POR pista: activarlo en la segunda no toca a la primera.
    editor.boost_box.setChecked(True)
    settings = panel.get_settings()
    assert settings["audio_boost"] is True
    assert settings["audio_track_settings"][1]["boost"] is True
    assert settings["audio_track_settings"][0]["boost"] is False

    # Elegir una pista concreta sigue funcionando (Español = índice 1).
    panel.audio_track_combo.setCurrentIndex(2)
    settings = panel.get_settings()
    assert settings["audio_stream_index"] == 1
    assert "Español" in settings["audio_stream_label"]
    assert settings["audio_track_titles"] == ["English", "Castellano"]


def test_apply_track_settings_to_all_tracks(qapp):
    """Un botón copia boost, ganancia y efectos a todas las pistas."""
    from src.ffmpeg import audio_fx
    from src.ui.settings_panel import SettingsPanel

    panel = SettingsPanel(hardware_info={})
    panel.show()
    panel.set_audio_tracks([
        {"audio_index": 0, "codec_name": "aac", "language": "eng",
         "title": "English", "channels": 2},
        {"audio_index": 1, "codec_name": "aac", "language": "spa",
         "title": "Español", "channels": 2},
        {"audio_index": 2, "codec_name": "ac3", "language": "fra",
         "title": "Commentaire", "channels": 2},
    ])
    editor = panel.audio_editor
    assert editor.apply_all_button.isEnabled()

    effects = audio_fx.default_effects()
    effects["enabled"] = True
    effects["eq"]["enabled"] = True
    effects["eq"]["bass"] = 5.0
    editor.boost_box.setChecked(True)
    editor.gain_spin.setValue(-2.5)
    editor.fx_panel.set_effects(effects, emit=True)

    editor.apply_all_button.click()
    tracks = panel.get_settings()["audio_track_settings"]
    expected = audio_fx.sanitize_effects(effects)
    for track in tracks:
        assert track["boost"] is True
        assert track["gain_db"] == -2.5
        assert track["effects"] == expected
    # Los nombres son de cada pista y no se copian.
    assert [track["title"] for track in tracks] == [
        "English", "Español", "Commentaire",
    ]

    # La fila copiada se ve y se carga al seleccionarla.
    editor.track_list.setCurrentRow(1)
    assert "boost" in editor.track_list.item(1).text()
    assert "gain -2.5 dB" in editor.track_list.item(1).text()
    assert editor.gain_spin.value() == -2.5
    assert editor.fx_panel.get_effects() == expected

    # Aplicar desde una pista SIN boost también apaga el boost de las demás;
    # la ganancia y los efectos se copian igual.
    editor.track_list.setCurrentRow(0)
    editor.boost_box.setChecked(False)
    editor.apply_all_button.click()
    settings = panel.get_settings()
    assert settings["audio_boost"] is False
    for track in settings["audio_track_settings"]:
        assert track["boost"] is False
        assert track["gain_db"] == -2.5
        assert track["effects"] == expected
    assert "boost" not in editor.track_list.item(1).text()

    # Entrar y salir de Join conserva lo copiado y no deja el botón activo
    # sobre la pista mezclada.
    panel.set_join_mode(True)
    assert not editor.apply_all_button.isEnabled()
    panel.set_join_mode(False)
    assert editor.apply_all_button.isEnabled()
    restored = panel.get_settings()["audio_track_settings"]
    assert [track["gain_db"] for track in restored] == [-2.5, -2.5, -2.5]
    assert [track["title"] for track in restored] == [
        "English", "Español", "Commentaire",
    ]


def test_apply_to_all_is_disabled_with_a_single_track(qapp):
    """Con una sola pista no hay nada que copiar."""
    from src.ui.settings_panel import SettingsPanel

    panel = SettingsPanel(hardware_info={})
    panel.set_audio_tracks([
        {"audio_index": 0, "codec_name": "aac", "channels": 2},
    ])
    assert not panel.audio_editor.apply_all_button.isEnabled()


# ==----------------------------------------------------------------------
# Boost con TODAS las pistas: cada pista con su medicion
# ==----------------------------------------------------------------------

def test_el_filtro_y_el_validador_salen_de_la_misma_tabla():
    """Anadir un valor al boost no puede tocar dos sitios.

    La tabla ``LOUDNORM_MEDIDAS`` es lo unico que sabe que clave de la medicion
    se escribe en que parametro del filtro y en que rango la acepta ffmpeg. El
    filtro y el validador la miran a los dos, asi que no pueden separarse: este
    test se genera desde la tabla, de modo que una fila nueva queda cubierta
    sin tocar el test.
    """
    from src.ffmpeg.runner import (
        LOUDNORM_CLAVES_OBLIGATORIAS,
        LOUDNORM_MEDIDAS,
        _build_loudnorm_filter,
        measurement_is_usable,
    )

    # Las obligatorias se derivan de la tabla (las que no tienen defecto), no
    # de una lista escrita a mano que se pueda quedar corta.
    assert set(LOUDNORM_CLAVES_OBLIGATORIAS) == {
        clave for clave, fila in LOUDNORM_MEDIDAS.items() if fila[2] is None}
    assert LOUDNORM_CLAVES_OBLIGATORIAS, "el boost de dos pasadas no puede "
    # quedarse sin claves obligatorias"

    dentro = {}
    for clave, (parametro, (bajo, alto), defecto) in LOUDNORM_MEDIDAS.items():
        dentro[clave] = 0.0 if defecto is not None else bajo

    # 1) El escritor escribe cada parametro de la tabla, con ese nombre.
    filtro = _build_loudnorm_filter(dentro)
    for clave, (parametro, _rango, _defecto) in LOUDNORM_MEDIDAS.items():
        assert "%s=" % parametro in filtro, (
            "el filtro no escribe %s (clave %s): %s" % (parametro, clave, filtro))
    assert "linear=true" in filtro

    # 2) El validador acepta lo que el escritor sabe escribir...
    assert measurement_is_usable(dentro) is True
    # ...y rechaza, para cada clave, lo que ffmpeg rechazaria.
    for clave, (parametro, (bajo, alto), _defecto) in LOUDNORM_MEDIDAS.items():
        for valor, debe_pasar in ((alto, True), (bajo, True),
                                  (alto + 1.0, False), (bajo - 1.0, False),
                                  (float("inf"), False), (float("-inf"), False),
                                  (float("nan"), False)):
            medicion = dict(dentro)
            medicion[clave] = valor
            assert measurement_is_usable(medicion) is debe_pasar, (
                "%s=%s deberia %s ser utilizable"
                % (parametro, valor, "" if debe_pasar else "no"))

    # 3) Una clave obligatoria que no viene no se inventa: se cae al
    #    loudnorm de una pasada.
    for clave in LOUDNORM_CLAVES_OBLIGATORIAS:
        medicion = dict(dentro)
        medicion.pop(clave)
        assert _build_loudnorm_filter(medicion) == "loudnorm=I=-16:TP=-1.5:LRA=11"

    # 4) La clave del loudness tambien sale de la tabla. No va al filtro: la
    #    consume la cadena de efectos para su ganancia, y por eso estaba
    #    escrita a mano y se perdia en silencio. Ahora cambiar el valor de ESA
    #    clave cambia la ganancia, que es la prueba de que se lee de aqui.
    from src.ffmpeg import audio_fx
    from src.ffmpeg.runner import LOUDNORM_CLAVE_LOUDNESS, build_boost_filter

    assert LOUDNORM_CLAVE_LOUDNESS in LOUDNORM_MEDIDAS
    cfg = audio_fx.default_effects()
    cfg["enabled"] = True
    cfg["compressor"]["enabled"] = True
    con_una = build_boost_filter(
        {"audio_fx": cfg}, dict(dentro, **{LOUDNORM_CLAVE_LOUDNESS: -26.75}))
    con_otra = build_boost_filter(
        {"audio_fx": cfg}, dict(dentro, **{LOUDNORM_CLAVE_LOUDNESS: -55.55}))
    assert "volume=" in con_una and "volume=" in con_otra
    assert con_una != con_otra, (
        "la cadena de efectos no lee la clave del loudness de la tabla")


MEDIDA = {
    "input_i": "-25.40", "input_tp": "-9.30", "input_lra": "8.70",
    "input_thresh": "-35.40", "target_offset": "0.0000",
}


def test_los_rangos_de_la_tabla_son_los_que_acepta_ffmpeg(tmp_path):
    """La tabla no dice lo que le parece: lo comprueba con el binario.

    Un rango equivocado en la tabla significa dos Landing Page distintas: el
    validador da por buena una medicion que ffmpeg va a rechazar, y el render
    entero se cae. Asi que por cada clave se mete un valor justo dentro del
    rango y otro justo fuera, y los dos tienen que coincidir con el veredicto
    de ffmpeg. Se genera desde la tabla, asi que una fila nueva se comprueba
    sola.
    """
    ffmpeg_path = _local_ffmpeg()
    if not ffmpeg_path:
        pytest.skip("sin ffmpeg local")

    from src.ffmpeg.loudnorm import measure_loudness
    from src.ffmpeg.runner import (
        LOUDNORM_MEDIDAS,
        _build_loudnorm_filter,
        measurement_is_usable,
    )

    tono = tmp_path / "tono.mkv"
    subprocess.run([ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                    "-c:a", "aac", str(tono)], capture_output=True, timeout=120)
    base = measure_loudness(ffmpeg_path, str(tono), timeout_seconds=120)
    assert isinstance(base, dict), base

    def ffmpeg_acepta(medicion):
        salida = tmp_path / "prueba.mkv"
        r = subprocess.run(
            [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(tono), "-af", _build_loudnorm_filter(medicion),
             "-c:a", "aac", str(salida)], capture_output=True, timeout=120)
        return r.returncode == 0

    for clave, (parametro, (bajo, alto), defecto) in LOUDNORM_MEDIDAS.items():
        for valor, debe_pasar in ((alto, True), (bajo, True),
                                  (alto + 1.0, False), (bajo - 1.0, False)):
            medicion = dict(base)
            medicion[clave] = valor
            assert measurement_is_usable(medicion) is debe_pasar, (
                "el validador y la tabla no coinciden en %s=%s"
                % (parametro, valor))
            assert ffmpeg_acepta(medicion) is debe_pasar, (
                "ffmpeg y la tabla no coinciden en %s=%s (rango %r)"
                % (parametro, valor, (bajo, alto)))


def _medida(loudness):
    m = dict(MEDIDA)
    m["input_i"] = loudness
    return m


def test_cada_pista_lleva_su_propia_medicion_en_el_filtro():
    """Conservar todas + boost = un loudnorm por pista, no uno para todas.

    Este era el agujero: se media la pista 0, se horneaba esa medicion en un
    unico ``-af`` y ese filtro lo recibian todas. En un mkv de dos pistas
    separadas 30 dB la segunda salia en -44.85 LUFS en vez de -16, sin error
    ni aviso.
    """
    from src.ffmpeg.runner import build_args

    args = build_args("/in.mkv", "/out.mkv", {
        "codec": "libx264", "bitrate": 1500, "audio": "copy",
        "audio_boost": True, "audio_stream_index": -1, "format": "mkv",
    }, loudnorm_meas=[_medida("-26.75"), _medida("-55.55")])

    cadena = args[args.index("-filter_complex") + 1]
    assert "[0:a:0]loudnorm=" in cadena, cadena
    assert "[0:a:1]loudnorm=" in cadena, cadena
    # Cada cadena lleva SU medicion: la de -26.75 y la de -55.55.
    assert "measured_I=-26.7500" in cadena
    assert "measured_I=-55.5500" in cadena
    assert cadena.count("linear=true") == 2, "los dos son dos pasadas"
    # Una salida por pista, y el video sigue en su sitio.
    assert [args[i + 1] for i, a in enumerate(args) if a == "-map"] == [
        "0:v:0", "[a0]", "[a1]"]
    assert "-af" not in args, "el -af de una sola medicion no debe estar"
    assert args[args.index("-c:a") + 1] == "aac"
    assert args[-1] == "/out.mkv"


def test_una_sola_pista_no_cambia_nada_de_lo_que_hacia_ayer():
    """Byte a byte: con una medicion, el comando es el de siempre.

    El cambio solo puede notarse cuando hay varias pistas. Si este test se
    rompe, se ha tocado el caso de un video normal, que es el 99% de los
    renders.
    """
    from src.ffmpeg.runner import build_args

    assert build_args("/in.mkv", "/out.mkv", {
        "codec": "libx264", "bitrate": 1500, "audio": "copy",
        "audio_boost": True, "audio_stream_index": 0, "format": "mp4",
    }, loudnorm_meas=MEDIDA) == [
        "-y", "-i", "/in.mkv", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-b:v", "1500k", "-map", "0:v:0", "-map", "0:a:0?",
        "-c:a", "aac", "-b:a", "192k",
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=-25.4000:measured_TP=-9.3000"
        ":measured_LRA=8.7000:measured_thresh=-35.4000:offset=0.0000:linear=true",
        "/out.mkv",
    ]


def test_una_pista_sin_medicion_no_arrastra_a_las_demas(monkeypatch):
    """Una pista no medible se degrada ella sola, no el archivo entero.

    Antes de este arreglo, una pista que no se podia medir (por ejemplo en
    silencio digital, que mide ``-inf``) hacia que ``measure_loudness_all_tracks``
    devolviera ``None`` para todo el archivo, y el boost caia al single-pass
    para todas. Ahora la lista lleva un ``None`` solo en esa pista: la buena
    conserva su medicion de dos pasadas y la muda se queda con el
    loudnorm de una pasada, que si la aguanta. Si no se puede medir NINGUNA,
    ahi si vuelve a ser ``None`` y manda el ``-af`` de siempre.
    """
    import src.ffmpeg.loudnorm as ln
    from src.ffmpeg.runner import build_args

    llamadas = []

    def falsa(ffmpeg_path, input_path, **kwargs):
        indice = kwargs.get("audio_stream_index")
        llamadas.append(indice)
        return None if indice == 1 else _medida("-26.75")

    monkeypatch.setattr(ln, "measure_loudness", falsa)
    mediciones = ln.measure_loudness_all_tracks("f", "v", track_count=2)
    assert llamadas == [0, 1], "se midieron las dos antes de rendirse"
    assert isinstance(mediciones, list) and len(mediciones) == 2
    assert mediciones[1] is None, "la pista sin medir se marca, no se inventa"
    assert ln.measurement_is_usable(mediciones[0])

    args = build_args("/in.mkv", "/out.mkv", {
        "codec": "libx264", "bitrate": 1500, "audio": "copy",
        "audio_boost": True, "audio_stream_index": -1, "format": "mkv",
    }, loudnorm_meas=mediciones)
    cadena = args[args.index("-filter_complex") + 1]
    # La buena con dos pasadas; la muda con el loudnorm de una pasada, que
    # es el unico que acepta una pista en silencio.
    assert "measured_I=-26.7500" in cadena
    assert "[0:a:1]loudnorm=I=-16:TP=-1.5:LRA=11[a1]" in cadena, cadena

    # Si NINGUNA pista se puede medir, no hay nada por pista que hacer.
    monkeypatch.setattr(ln, "measure_loudness", lambda *a, **k: None)
    assert ln.measure_loudness_all_tracks("f", "v", track_count=2) is None

    # Sin pistas de audio no hay nada que medir por pista.
    assert ln.measure_loudness_all_tracks("f", "v", track_count=0) is None

    args = build_args("/in.mkv", "/out.mkv", {
        "codec": "libx264", "bitrate": 1500, "audio": "copy",
        "audio_boost": True, "audio_stream_index": -1, "format": "mkv",
    }, loudnorm_meas=None)
    assert "-filter_complex" not in args
    assert args[args.index("-af") + 1] == "loudnorm=I=-16:TP=-1.5:LRA=11"


def test_medir_por_pista_solo_cuando_se_conservan_todas(monkeypatch):
    """La decision de medir N pistas y la de aplicar N filtros, la misma."""
    import src.processing.pipeline as pl

    settings = {"audio_boost": True, "audio": "copy", "format": "mp4"}
    vistos = []

    def todas(*args, **kwargs):
        vistos.append(("todas", kwargs.get("track_count")))
        return [_medida("-26.75"), _medida("-55.55")]

    def una(*args, **kwargs):
        vistos.append(("una", kwargs.get("audio_stream_index")))
        return _medida("-26.75")

    monkeypatch.setattr(pl, "measure_loudness_all_tracks", todas)
    monkeypatch.setattr(pl, "measure_loudness", una)
    monkeypatch.setattr(pl, "_get_duration_seconds", lambda *a, **k: 30.0)

    assert pl._measure_if_needed("f", "v", dict(settings, audio_stream_index=-1))
    assert vistos.pop() == ("todas", None), "con keep-all se mide cada pista"

    assert pl._measure_if_needed("f", "v", dict(settings, audio_stream_index=1))
    assert vistos.pop() == ("una", 1), "con una pista se mide solo esa"

    # El preview no ve mas de una pista: medir N ahi es trabajo tirado.
    assert pl._measure_if_needed("f", "v", dict(settings, audio_stream_index=-1),
                                 per_track=False)
    assert vistos.pop() == ("una", -1)


def test_el_boost_real_normaliza_cada_pista(tmp_path):
    """Con ffmpeg de verdad: las dos pistas del mkv terminan en -16 LUFS."""
    ffmpeg_path = _local_ffmpeg()
    if not ffmpeg_path:
        pytest.skip("sin ffmpeg local")

    import src.processing.pipeline as pl
    from src.ffmpeg.loudnorm import measure_loudness
    from src.ffmpeg.runner import build_args

    # Dos pistas a 30 dB de diferencia: si el boost se aplica a cada una, las
    # dos llegan al objetivo; si se aplica la de la primera, la segunda se
    # queda donde estaba.
    entrada = tmp_path / "dos-pistas.mkv"
    subprocess.run([
        ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=1200:duration=3",
        "-filter_complex", "[1:a]volume=-5dB[a0];[2:a]volume=-35dB[a1]",
        "-map", "0:v", "-map", "[a0]", "-map", "[a1]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(entrada),
    ], capture_output=True, timeout=180)
    assert entrada.exists()

    settings = {"codec": "libx264", "bitrate": 1500, "audio": "copy",
                "audio_boost": True, "audio_stream_index": -1, "format": "mkv"}
    medicion = pl._measure_if_needed(ffmpeg_path, str(entrada), settings)
    assert isinstance(medicion, list) and len(medicion) == 2, medicion
    # La medicion de la segunda pista es la suya, no la de la primera.
    assert float(medicion[1]["input_i"]) < float(medicion[0]["input_i"]) - 10

    salida = tmp_path / "salida.mkv"
    subprocess.run(
        [ffmpeg_path] + build_args(str(entrada), str(salida), settings,
                                   loudnorm_meas=medicion),
        capture_output=True, timeout=300)
    assert salida.exists(), "ffmpeg no produjo salida"

    niveles = []
    for indice in (0, 1):
        medido = measure_loudness(ffmpeg_path, str(salida),
                                  audio_stream_index=indice)
        assert isinstance(medido, dict), "la pista %d no se pudo medir" % indice
        niveles.append(float(medido["input_i"]))
    assert all(abs(n + 16.0) <= 1.0 for n in niveles), (
        "las dos pistas deberian quedar en -16 LUFS: %r" % (niveles,))


def test_el_boost_real_normaliza_cada_pista_en_la_ruta_ia(tmp_path):
    """La ruta IA tambien: el temporal lleva las dos pistas ya normalizadas.

    Aqui el audio se codifica aparte a un .mka y luego se copia al contenedor
    final, asi que un -af por pista tiene que hornearse ahi. Si se dejase el
    -af de una sola medicion, la segunda pista perdiere la normalizacion igual
    que en la ruta estandar.
    """
    ffmpeg_path = _local_ffmpeg()
    if not ffmpeg_path:
        pytest.skip("sin ffmpeg local")

    import src.processing.pipeline as pl
    from src.ffmpeg.loudnorm import measure_loudness

    entrada = tmp_path / "dos-pistas.mkv"
    subprocess.run([
        ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=1200:duration=3",
        "-filter_complex", "[1:a]volume=-5dB[a0];[2:a]volume=-35dB[a1]",
        "-map", "0:v", "-map", "[a0]", "-map", "[a1]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(entrada),
    ], capture_output=True, timeout=180)
    assert entrada.exists()

    # El "video escalado" de la ruta IA: mismo contenido, otro contenedor.
    escalado = tmp_path / "escalado.mkv"
    subprocess.run([ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(entrada), "-c:v", "copy", "-c:a", "copy",
                    str(escalado)], capture_output=True, timeout=180)
    assert escalado.exists()

    settings = {"codec": "libx264", "bitrate": 1500, "audio": "copy",
                "audio_boost": True, "audio_stream_index": -1, "format": "mp4"}
    audio_file = pl._encode_audio_parallel(ffmpeg_path, str(entrada),
                                           settings=settings)
    assert audio_file, "la ruta IA tiene que codificar el audio"
    assert audio_file.endswith(".mka"), (
        "con varias pistas el temporal es multi-pista: %s" % audio_file)
    try:
        ok = pl._mux_audio(ffmpeg_path, str(entrada), str(escalado),
                           audio_codec="copy", audio_boost=True,
                           container_format="mp4", audio_file=audio_file,
                           audio_stream_index=-1, settings=settings)
        assert ok, "el mux del audio no llego a hacerse"
        niveles = []
        for indice in (0, 1):
            medido = measure_loudness(ffmpeg_path, str(escalado),
                                      audio_stream_index=indice)
            assert isinstance(medido, dict), "la pista %d no salio" % indice
            niveles.append(float(medido["input_i"]))
        assert all(abs(n + 16.0) <= 1.0 for n in niveles), (
            "las dos pistas deberian quedar en -16 LUFS: %r" % (niveles,))
    finally:
        if audio_file and os.path.exists(audio_file):
            os.remove(audio_file)


def _mkv_de_pistas(ffmpeg_path, ruta, volumes, etiquetas=()):
    """Mkv con una pista de audio por volumen, opcionalmente etiquetadas.

    Un volumen de -120 dB es silencio digital: es la pista que antes tumbaba
    el render entero.
    """
    cmd = [ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=2"]
    for n in range(len(volumes)):
        cmd += ["-f", "lavfi", "-i",
                "sine=frequency=%d:duration=2" % (440 + n * 400)]
    grafo = ";".join("[%d:a]volume=%ddB[a%d]" % (n + 1, v, n)
                     for n, v in enumerate(volumes))
    cmd += ["-filter_complex", grafo, "-map", "0:v"]
    for n in range(len(volumes)):
        cmd += ["-map", "[a%d]" % n]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"]
    for n, (lenguaje, titulo) in enumerate(etiquetas):
        cmd += ["-metadata:s:a:%d" % n, "language=%s" % lenguaje,
                "-metadata:s:a:%d" % n, "title=%s" % titulo]
    cmd += [str(ruta)]
    subprocess.run(cmd, capture_output=True, timeout=180)
    assert ruta.exists()
    return ruta


def _etiquetas_de_audio(ffmpeg_path, ruta):
    import json

    from src.ffmpeg.runner import get_ffprobe_path

    p = subprocess.run([get_ffprobe_path(), "-v", "error",
                        "-select_streams", "a", "-show_entries",
                        "stream=index:stream_tags=language,title",
                        "-of", "json", str(ruta)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return [(s.get("tags") or {}).get("language", "")
            for s in json.loads(p.stdout or "{}").get("streams", [])]


def _ajustes_de_boost(**extra):
    ajustes = {"codec": "libx264", "bitrate": 1500, "mode": "Standard",
               "resolution": "original", "audio": "copy", "audio_boost": True,
               "audio_stream_index": -1, "format": "mkv"}
    ajustes.update(extra)
    return ajustes


def test_una_pista_muda_no_tumba_el_render_ni_deja_sin_normalizar_a_las_otras(
        tmp_path):
    """Una pista muda se salta; la otra sigue saliendo normalizada.

    Una pista en silencio digital mide ``-inf``, y ese valor horneado en
    ``measured_I`` hace que ffmpeg rechace el comando entero: antes el render
    terminaba sin escribir nada, y el usuario se perdia tambien las pistas
    buenas. Aqui la muda se queda con el loudnorm de una pasada (que si la
    aguanta) y la otra conserva su medicion de dos pasadas.
    """
    ffmpeg_path = _local_ffmpeg()
    if not ffmpeg_path:
        pytest.skip("sin ffmpeg local")

    import src.processing.pipeline as pl
    from src.ffmpeg.loudnorm import measure_loudness
    from src.ffmpeg.runner import measurement_is_usable

    entrada = _mkv_de_pistas(ffmpeg_path, tmp_path / "con-muda.mkv", [-5, -120])
    medicion = pl._measure_if_needed(ffmpeg_path, str(entrada),
                                    _ajustes_de_boost())
    assert isinstance(medicion, list) and len(medicion) == 2, medicion
    # La pista buena se mide; la muda se marca como no medible, no se inventa.
    assert measurement_is_usable(medicion[0])
    assert not measurement_is_usable(medicion[1]), (
        "una medicion -inf no puede entrar en un filtro loudnorm: %r"
        % (medicion[1],))

    salida = tmp_path / "salida.mkv"
    ok = pl.compress_video(ffmpeg_path, str(entrada), str(salida),
                           _ajustes_de_boost())
    assert ok, "una pista muda no puede costar el render entero"
    assert salida.exists(), "no se escribio ninguna salida"

    buena = measure_loudness(ffmpeg_path, str(salida), audio_stream_index=0)
    assert isinstance(buena, dict)
    assert abs(float(buena["input_i"]) + 16.0) <= 1.0, (
        "la pista buena sigue normalizandose: %r" % buena["input_i"])


def test_las_pistas_conservadas_conservan_su_idioma_y_su_titulo(tmp_path):
    """Guardar pistas para elegirlas no sirve si ya no se distinguen.

    Un stream filtrado no hereda los metadatos del stream de entrada, asi que
    sin el mapeo explicito las dos pistas salen sin idioma ni titulo: dos
    "Track 1" iguales en el reproductor, con el render "correcto".
    """
    ffmpeg_path = _local_ffmpeg()
    if not ffmpeg_path:
        pytest.skip("sin ffmpeg local")

    import src.processing.pipeline as pl

    import json

    entrada = _mkv_de_pistas(ffmpeg_path, tmp_path / "etiquetado.mkv", [-5, -35],
                             etiquetas=(("eng", "Original"),
                                        ("spa", "Comentario")))
    assert _etiquetas_de_audio(ffmpeg_path, entrada) == ["eng", "spa"]

    salida = tmp_path / "salida.mkv"
    ok = pl.compress_video(ffmpeg_path, str(entrada), str(salida),
                           _ajustes_de_boost())
    assert ok and salida.exists()
    assert _etiquetas_de_audio(ffmpeg_path, salida) == ["eng", "spa"], (
        "las pistas conservadas tienen que seguir siendo identificables")

    # Y el titulo tambien, no solo el idioma.
    from src.ffmpeg.runner import get_ffprobe_path

    p = subprocess.run([get_ffprobe_path(), "-v", "error",
                        "-select_streams", "a", "-show_entries",
                        "stream=index:stream_tags=title", "-of", "json",
                        str(salida)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    titulos = [(s.get("tags") or {}).get("title", "")
               for s in json.loads(p.stdout or "{}").get("streams", [])]
    assert titulos == ["Original", "Comentario"], titulos


def test_el_mapeo_de_metadatos_usa_el_mismo_indice_que_el_filtro():
    """Cada ``-map_metadata`` empareja la pista i de salida con la i de entrada.

    Los tres sitios que pintan el grafo de filtros usan entradas distintas
    (la ruta estandar codifica el audio en la 0, el mux lo toma de la 1), asi
    que el indice de la entrada no puede estar escrito a mano.
    """
    from src.ffmpeg.runner import build_per_stream_boost_args

    args = build_per_stream_boost_args({}, [_medida("-26.75"), _medida("-55.55")],
                                      audio_input="0")
    assert args[args.index("-map_metadata:s:a:0") + 1] == "0:s:a:0"
    assert args[args.index("-map_metadata:s:a:1") + 1] == "0:s:a:1"

    args_mux = build_per_stream_boost_args(
        {}, [_medida("-26.75"), _medida("-55.55")], audio_input="1")
    assert args_mux[args_mux.index("-map_metadata:s:a:0") + 1] == "1:s:a:0"
    assert args_mux[args_mux.index("-map_metadata:s:a:1") + 1] == "1:s:a:1"

    # El mapeo de cada pista va DESPUES de su propio -map, y hay uno por pista.
    # (El -map del video lo pone build_args, que es quien lo pone siempre.)
    mapeos = [a for a in args if a.startswith("-map_metadata:s:a:")]
    assert len(mapeos) == 2, mapeos
    assert args.count("-map") == 2, "una salida por pista de audio"


def test_ai_rendered_bitrate_is_hidden_without_active_ai_and_shown_when_active():
    """A default model selection must not imply an active AI pipeline."""
    from types import SimpleNamespace
    from src.ui.main_window import MainWindow

    class _Settings:
        def __init__(self):
            self.value = None

        def set_ai_bitrate(self, value):
            self.value = value

    class _Step:
        def __init__(self, name, active, scale=1):
            self.name = name
            self.active = active
            self.scale = scale

        def get_selected_model_info(self):
            return {"engine_id": "fake", "scale": self.scale}

    settings = _Settings()
    workflow = SimpleNamespace(
        middle_steps=[_Step("Upscale", False, 4), _Step("Interp", False)]
    )
    obj = SimpleNamespace(
        workflow=workflow,
        settings_panel=settings,
        _input_width=1920,
        _input_height=1080,
        _input_bitrate_kbps=4000,
    )

    MainWindow._update_ai_rendered_bitrate(obj)
    assert settings.value == ""

    workflow.middle_steps[1].active = True
    MainWindow._update_ai_rendered_bitrate(obj)
    assert settings.value.startswith("AI Rendered bitrate:")
    # Interp activo duplica los FPS: la estimación dobla el bitrate base
    # (4.000 -> ~8.000) aunque Upscale siga inactivo, y lo etiqueta.
    assert "8,000" in settings.value
    assert "2x FPS" in settings.value


def test_run_ffmpeg_reports_machine_progress_incrementally(monkeypatch):
    """The runner must parse FFmpeg's pipe progress, not buffered \r stats."""
    import src.ffmpeg.runner as runner

    class _Pipe:
        def __init__(self, lines):
            self._lines = iter(lines)
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._lines)

        def close(self):
            self.closed = True

    class _Proc:
        def __init__(self, command):
            self.command = command
            self.stdout = _Pipe([
                "Duration: 00:00:10.00, start: 0.000000\n",
                "out_time_us=0\n",
                "out_time_us=5000000\n",
                "out_time_us=10000000\n",
                "progress=end\n",
            ])
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def poll(self):
            return self.returncode

    processes = []

    def _popen(command, **kwargs):
        proc = _Proc(command)
        processes.append(proc)
        return proc

    monkeypatch.setattr(runner.subprocess, "Popen", _popen)
    progress = []
    assert runner.run_ffmpeg("ffmpeg", ["-i", "in", "out"], progress_callback=progress.append)
    assert "-progress" in processes[0].command
    assert progress == [50, 100]


def test_parallel_audio_progress_uses_selected_track(monkeypatch):
    """Parallel audio encoding emits monotonic percentages and maps 0:a:N."""
    from pathlib import Path
    import src.processing.pipeline as pipeline

    class _Pipe:
        def __init__(self, lines):
            self._lines = iter(lines)
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._lines)

        def close(self):
            self.closed = True

    class _Proc:
        def __init__(self, command):
            self.command = command
            self.stdout = _Pipe([
                "out_time_us=0\n",
                "out_time_us=5000000\n",
                "out_time_us=10000000\n",
                "progress=end\n",
            ])
            self.stderr = _Pipe([])
            self.returncode = 0
            Path(command[-1]).write_bytes(b"audio")

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    processes = []
    monkeypatch.setattr(
        pipeline.subprocess,
        "Popen",
        lambda command, **kwargs: (processes.append(_Proc(command)) or processes[-1]),
    )
    monkeypatch.setattr(pipeline, "_get_duration_seconds", lambda *a, **k: 10.0)
    events = []
    path = pipeline._encode_audio_parallel(
        "ffmpeg", "input.mkv",
        {"audio": "aac", "audio_boost": False, "format": "mp4", "audio_stream_index": 1},
        phase_cb=events.append,
    )
    try:
        assert path and os.path.exists(path)
        assert "0:a:1?" in processes[0].command
        assert [e["pct"] for e in events if e["ev"] == "progress"] == [0, 50, 100]
    finally:
        if path:
            os.remove(path)


def test_codec_table_resolves_10_12bit_pix_fmt():
    """resolve_codec derives 8/10/12-bit pixel formats from the table."""
    from src.config import resolve_codec

    assert resolve_codec("libx265_12bit") == ("libx265", ["-pix_fmt", "yuv420p12le"])
    assert resolve_codec("libx265_10bit") == ("libx265", ["-pix_fmt", "yuv420p10le"])
    assert resolve_codec("hevc_nvenc_10bit") == ("hevc_nvenc", ["-pix_fmt", "p010le"])
    # ProRes/DNxHR carry their profile as extra args.
    real, extra = resolve_codec("dnxhr_hq")
    assert real == "dnxhd"
    assert "-profile:v" in extra and "dnxhr_hq" in extra
    # Unknown codec falls back to its own id with no extra args.
    assert resolve_codec("totally_unknown") == ("totally_unknown", [])


def test_codec_table_vendors_and_known_codecs():
    """The fixed lists derive from the declarative table (lossless/mezzanine included)."""
    from src.config import ALL_KNOWN_CODECS, codecs_for_vendor, get_codec_entry, get_codec_label

    cpu_ids = [cid for cid, _ in codecs_for_vendor("cpu")]
    for new_codec in ("ffv1", "prores_ks", "dnxhr_hq", "libx265_12bit"):
        assert new_codec in cpu_ids
        assert new_codec in [cid for cid, _ in ALL_KNOWN_CODECS["CPU"]]

    assert get_codec_entry("ffv1")["mp4_incompatible"] is True
    assert get_codec_entry("prores_ks")["container"] == "mov"
    assert get_codec_label("ffv1") == "FFV1 (lossless)"
    assert get_codec_entry("nope") is None
    assert get_codec_label("nope") == "nope"


def test_coerce_output_switches_container_for_mp4_incompatible_codecs():
    """FFV1/ProRes/DNxHR auto-switch away from MP4; 12-bit HEVC stays."""
    from src.processing.pipeline import _coerce_output_for_codec

    out, settings = _coerce_output_for_codec(
        "/tmp/out.mp4", {"codec": "ffv1", "format": "mp4"}
    )
    assert out == "/tmp/out.mkv" and settings["format"] == "mkv"

    out, settings = _coerce_output_for_codec(
        "/tmp/out.mp4", {"codec": "prores_ks", "format": "mp4"}
    )
    assert out == "/tmp/out.mov" and settings["format"] == "mov"

    out, settings = _coerce_output_for_codec(
        "/tmp/out.mp4", {"codec": "dnxhr_hq", "format": "mp4"}
    )
    assert out == "/tmp/out.mkv" and settings["format"] == "mkv"

    # MP4-compatible codecs are not rewritten, and non-mp4 formats untouched.
    out, settings = _coerce_output_for_codec(
        "/tmp/out.mp4", {"codec": "libx265_12bit", "format": "mp4"}
    )
    assert out == "/tmp/out.mp4" and settings["format"] == "mp4"
    out, settings = _coerce_output_for_codec(
        "/tmp/out.mkv", {"codec": "ffv1", "format": "mkv"}
    )
    assert out == "/tmp/out.mkv" and settings["format"] == "mkv"


# ==--------------------------------------------------------------------==
# Standalone runner (works even without pytest installed)
# ==--------------------------------------------------------------------==

if __name__ == "__main__":
    import pytest as _pytest
    sys.exit(_pytest.main([__file__, "-v"]))


def test_the_gui_thread_never_waits_for_the_disk_to_persist_a_phase(tmp_path,
                                                                  monkeypatch):
    """Anotar una fase no toca el disco; el escritor es quien va al fsync.

    Antes, ``_on_phase_event`` llamaba a ``task_history.update_phase`` desde el
    hilo de la GUI, y eso releia el historial entero y lo reescribia entero con
    ``fsync``: una vez por fase y por fotograma, con el disco ya ocupado por el
    render. Medido, eran 19 escrituras por segundo y el bucle de eventos se
    retrasaba justo en proporción a la latencia del disco.

    Aquí se comprueba lo que de verdad importa: la anotación no llama a
    ``_save_raw`` ni una vez, y ``flush`` es lo que garantiza el disco.
    """
    import src.task_history as th
    from src.task_persist import _PhaseWriter

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    th.start_task("t1", "a.mp4")

    saves = []
    real_save = th._save_raw
    monkeypatch.setattr(th, "_save_raw", lambda tasks: saves.append(1) or real_save(tasks))

    writer = _PhaseWriter()
    # 200 eventos de progreso: lo que son 40 fotogramas de IA con dos motores.
    for pct in range(200):
        writer.note_phase_event("t1", {"id": "engine-a", "ev": "progress", "pct": pct})
    assert saves == [], "anotar una fase no puede escribir a disco"

    assert writer.flush(timeout=10) is True
    # 200 eventos de progreso de la MISMA fase son una escritura: lo que se
    # guarda es el ultimo, no los 200.
    assert len(saves) == 1, "las 200 anotaciones debian fundirse en una escritura"
    task = [t for t in th._load_raw() if t["task_id"] == "t1"][0]
    phases = task["phases"]
    assert len(phases) == 1
    assert phases[0]["phase_id"] == "engine-a"
    assert phases[0]["pct"] == 199, "lo que se guarda es el ultimo, no la lista"


def test_the_phase_order_and_the_queue_transitions_survive_the_writer(tmp_path,
                                                                    monkeypatch):
    """El escritor aplana el progreso, pero no el orden ni las transiciones.

    Son las dos cosas de las que depende el resto: el orden en que se pintan las
    fases de una tarea, y la cadena de estados de la cola. ``task_queue``
    valida las transiciones, asi que saltarse "muxing" dejaria un "publishing"
    invalido y el item atascado. Los repetidos se tiran; los distintos no.
    """
    import src.task_history as th
    import src.task_queue as tq
    from src.task_persist import _PhaseWriter

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    th.start_task("t1", "a.mp4")
    qid = tq.enqueue(name="a.mp4", input_path="in", output_path="out", settings={})
    tq.set_status(qid, "running")

    writer = _PhaseWriter()
    # Las fases llegan en este orden y asi se tienen que guardar.
    for phase_id, ev in (("probe", "start"), ("engine-a", "start"),
                         ("engine-a", "progress"), ("mux", "start")):
        writer.note_phase_event("t1", {"id": phase_id, "ev": ev, "pct": 0})

    # Diez "muxing" seguidos desde el progreso del mux, y despues "publishing".
    for _ in range(10):
        writer.note_phase_event("t1", {"id": "mux", "ev": "progress", "pct": 50})
        writer.note_queue_status(qid, "muxing")
    writer.note_queue_status(qid, "publishing")

    assert writer.flush(timeout=10) is True

    task = [t for t in th._load_raw() if t["task_id"] == "t1"][0]
    assert [p["phase_id"] for p in task["phases"]] == \
        ["probe", "engine-a", "mux"], "el orden es el de primera aparicion"
    mux = [p for p in task["phases"] if p["phase_id"] == "mux"][0]
    assert mux["pct"] == 50, "gana el ultimo progreso, no el primero"

    item = tq.get_item(qid)
    assert item["status"] == "publishing", "la cadena de estados se respeta"
    estados = [h["to"] for h in item["state_history"]]
    assert estados == ["running", "muxing", "publishing"], \
        "los repetidos se tiran, los distintos no"


def test_a_queue_status_never_skips_a_step_and_never_gets_stuck(tmp_path,
                                                                monkeypatch):
    """``muxing`` y ``publishing`` van uno detrás de otro, porque la cola los valida.

    Es el motivo de que el escritor no pueda aplicar "último gana" a la cola: si
    dos eventos se fundieran en uno y se perdiera el intermedio, el
    ``publishing`` llegaria desde ``running``, que no es una transicion
    valida, y el item se quedaria encolado para siempre sin que nadie lo dijera.
    """
    import src.task_queue as tq
    from src.task_persist import _PhaseWriter

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="a.mp4", input_path="in", output_path="out", settings={})
    tq.set_status(qid, "running")

    writer = _PhaseWriter()
    writer.note_queue_status(qid, "muxing")
    writer.note_queue_status(qid, "publishing")
    writer.note_queue_status(qid, "publishing")  # repetido: fuera
    assert writer.flush(timeout=10) is True

    item = tq.get_item(qid)
    assert item["status"] == "publishing"
    assert [h["to"] for h in item["state_history"]] == ["running", "muxing", "publishing"]


def test_a_failed_write_is_retried_and_the_queue_recovers(tmp_path, monkeypatch):
    """Un fallo de escritura no puede dejar el item de la cola atascado.

    El deduplicador tiene que comparar contra lo ultimo que se **escribio**,
    no contra lo ultimo que se pidio. Si compara contra lo pedido, un solo
    fallo —disco lleno a mitad de un render— basta para que todos los
    reintentos identicos se descarten como repetidos, y el item se queda en
    "running" para siempre. Al reiniciar, ``recover_interrupted`` reencolaba un
    render que ya estaba hecho.

    Las fases no tienen ese problema porque cada evento vuelve a pedirlas, asi
    que el defecto es de la cola y aqui se queda en la cola.
    """
    import src.task_queue as tq
    from src.task_persist import _PhaseWriter

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    qid = tq.enqueue(name="a.mp4", input_path="i", output_path="o", settings={})
    assert tq.set_status(qid, "running")

    intentos = [0]
    real = tq._save_raw

    def falla_el_primero(items):
        intentos[0] += 1
        if intentos[0] <= 1:
            raise OSError("disco lleno")
        return real(items)

    monkeypatch.setattr(tq, "_save_raw", falla_el_primero)

    writer = _PhaseWriter()
    writer.note_queue_status(qid, "muxing")
    assert writer.flush(timeout=10) is True
    assert tq.get_item(qid)["status"] == "running", "el primer intento se perdio"

    # El render sigue mandando el mismo estado en cada evento de progreso del
    # mux. Antes estos cinco se descartaban como repetidos y no pasaba nada.
    for _ in range(5):
        writer.note_queue_status(qid, "muxing")
    assert writer.flush(timeout=10) is True
    assert tq.get_item(qid)["status"] == "muxing", (
        "tras el fallo, el siguiente evento debió reintentar y salir bien")

    # Y de ahi sigue avanzando solo, con la cadena de transiciones intacta.
    writer.note_queue_status(qid, "publishing")
    assert writer.flush(timeout=10) is True
    item = tq.get_item(qid)
    assert item["status"] == "publishing"
    assert [h["to"] for h in item["state_history"]] == \
        ["running", "muxing", "publishing"]
    assert intentos[0] >= 3, "hubo que reintentar de verdad"


def test_a_closing_phase_is_written_as_a_close_and_not_merged_away(tmp_path,
                                                                 monkeypatch):
    """Un cierre se escribe entero, aunque llegue con un progreso colgando.

    El worker cierra cada fase con un ``end`` como ultimo evento, y para el mux
    es un ``progress`` al 100 seguido de ese ``end`` (pipeline.py). Si el
    escritor aplicara "gana el ultimo" sin mas, el ``end`` se escribiria como
    un progreso mas y la fase quedaria en "running" para siempre en el archivo,
    que es lo unico que se lee al abrir el programa.

    Y no se defiende del progreso que llegase *despues* de un cierre, porque el
    worker no lo emite: hacerlo exigiria llevar el registro de que fases estan
    cerradas, que es estado que nadie usaria.
    """
    import src.task_history as th
    from src.task_persist import _PhaseWriter

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    th.start_task("t1", "a.mp4")

    writer = _PhaseWriter()
    # La secuencia real del mux: progreso al 100 y luego el cierre.
    writer.note_phase_event("t1", {"id": "mux", "ev": "progress", "pct": 100,
                                   "label": "Finalizing / Mux"})
    writer.note_phase_event("t1", {"id": "mux", "ev": "end"})
    assert writer.flush(timeout=10) is True

    fases = {p["phase_id"]: p for p in
             [t for t in th._load_raw() if t["task_id"] == "t1"][0]["phases"]}
    assert fases["mux"]["status"] == "done", "el cierre gana al progreso al 100"
    # El 'end' va sin etiqueta ni porcentaje, igual que antes de este cambio:
    # la etiqueta se conserva y el porcentaje queda en 0.
    assert fases["mux"]["label"] == "Finalizing / Mux", "el cierre no borra la etiqueta"
    assert fases["mux"]["pct"] == 0

    # Un fallo es el otro cierre, y tambien se escribe entero.
    writer.note_phase_event("t1", {"id": "engine-b", "ev": "progress", "pct": 30,
                                   "label": "SwinIR"})
    writer.note_phase_event("t1", {"id": "engine-b", "ev": "failed",
                                   "msg": "out of memory"})
    assert writer.flush(timeout=10) is True
    fases = {p["phase_id"]: p for p in
             [t for t in th._load_raw() if t["task_id"] == "t1"][0]["phases"]}
    assert fases["engine-b"]["status"] == "failed"
    assert fases["engine-b"]["label"] == "SwinIR"


def test_a_watcher_that_looks_alive_but_is_not_watching_still_gets_the_work(
        tmp_path, monkeypatch):
    """"Hay vigilante?" tiene que ser un dato, no una suposición.

    El fallo medido no era un error de tecleo. ``_start`` decidía con
    ``Thread.is_alive()``, y un hilo que ya ha decidido retirarse sigue vivo:
    durante esa ventana la nota se quedaba sin vigilante y ``flush`` se comía
    el tiempo de espera entero. Pasaba en 2 de 400 volcados, con el hilo de la
    GUI parado, que es justo lo que este módulo vino a arreglar.

    Aquí esa condición se provoca en vez de esperarla. Se coloca un hilo vivo
    que no vigila nada, que es exactamente el estado que el código no sabía
    distinguir de "hay alguien mirando". Si la pregunta vuelve a deducirse del
    hilo, este test se cuelga y falla.
    """
    import threading

    import src.task_history as th
    from src.task_persist import _PhaseWriter

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    th.start_task("t1", "a.mp4")

    escritor = _PhaseWriter()
    # El hilo tonto: vivo, y completamente ajeno al escritor. Es el intruso que
    # el código anterior tomaba por su propio vigilante.
    parado = threading.Event()
    intruso = threading.Thread(target=parado.wait, daemon=True,
                               name="intruso")
    intruso.start()
    # Los dos nombres que ha usado el atributo del vigilante. Se ponen los dos
    # para que el test valga tanto si se deduce del hilo como si no.
    escritor._watcher = intruso
    escritor._thread = intruso

    escritor.note_phase_event("t1", {"id": "engine-a", "ev": "progress",
                                     "pct": 7})

    assert escritor.flush(timeout=2) is True, (
        "el intruso se compro como vigilante y la nota se quedo sin escribir")
    fases = [t for t in th._load_raw() if t["task_id"] == "t1"][0]["phases"]
    assert fases[0]["pct"] == 7, "la nota tiene que haber llegado al disco"
    # Y la pregunta, respondida como dato: hay vigilante.
    assert escritor._watching is True, "la vida del vigilante tiene que ser un dato"
    parado.set()


def test_cerrar_espera_a_lo_que_ya_esta_escribiendo_y_no_espera_para_siempre(
        tmp_path, monkeypatch):
    """``flush`` espera a un volcado en curso, y se rinde si el vigilante se atasca.

    ``flush`` se llama en el hilo de la GUI al terminar un render, al terminar
    su preview y al cerrar. Con una escritura en curso tiene que esperarla: si
    no, el "listo" que dice y el archivo no coinciden, y el ``finish_task`` de
    justo detrás escribiría un cierre sobre fases que aún no están en disco.

    Y si el vigilante no vuelve —disco colgado, un ``fsync`` que no termina—
    tiene que rendirse pronto. Diez segundos de hilo de la GUI parado son
    exactamente el "no responde" que esto vino a quitar, y un volcado que no
    se puede escribir no se va a escribir por esperar más.
    """
    import threading
    import time

    import src.task_history as th
    from src.task_persist import _PhaseWriter

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    th.start_task("t1", "a.mp4")
    real = th._save_raw

    escritor = _PhaseWriter()
    puerta = threading.Event()

    def bloqueado(tasks):
        puerta.wait(30)
        return real(tasks)

    monkeypatch.setattr(th, "_save_raw", bloqueado)

    # 1) Con una escritura en curso, flush NO dice que ya esta todo escrito.
    escritor.note_phase_event("t1", {"id": "engine-a", "ev": "progress",
                                     "pct": 12})
    assert escritor.flush(timeout=0.3) is False, (
        "flush dio por escrito algo que el vigilante tenia en la mano")

    # 2) Cuando el volcado termina, flush lo confirma y los datos estan ahi.
    puerta.set()
    assert escritor.flush(timeout=10) is True
    fases = [t for t in th._load_raw() if t["task_id"] == "t1"][0]["phases"]
    assert fases[0]["pct"] == 12, "el volcado en curso tiene que haber aterrizado"

    # 3) Si el vigilante se atasca de verdad, flush se rinde en un rato.
    atasco = threading.Event()
    monkeypatch.setattr(th, "_save_raw", lambda tasks: atasco.wait(30))
    escritor.note_phase_event("t1", {"id": "mux", "ev": "progress", "pct": 50})
    t0 = time.perf_counter()
    listo = escritor.flush()          # sin timeout: usa el que trae
    dt = time.perf_counter() - t0
    assert listo is False, "no puede decir que esta listo si el vigilante no volvio"
    assert dt < 3.5, (
        "flush se paro %.1f s en el hilo de la GUI; tiene que rendirse antes" % dt)
    atasco.set()
    monkeypatch.setattr(th, "_save_raw", real)
    assert escritor.flush(timeout=10) is True, "y luego se recupera solo"


def test_cerrar_la_ventana_con_una_escritura_que_no_llega_no_dice_que_si(
        qapp, tmp_path, monkeypatch, caplog):
    """Se cierra la ventana de verdad, con el disco negandose a guardar.

    Todo lo demas del escritor se comprueba con el escritor de-alone. Esta es
    la prueba de lo que el usuario nota: la ventana, el boton de cerrar, y un
    render a media escribir. Antes, esto se perdia en silencio —el archivo se
    quedaba sin la fase, el cierre se daba por bueno y no decia nada— porque
    ``_write`` se comia el ``False`` de ``update_phase`` mientras miraba con
    cuidado el de ``set_status``.

    El sabotaje es el de verdad: ``_save_raw`` devuelve ``False``, que es lo
    que hace la de ``task_history`` cuando el fsync falla.
    """
    import logging
    import time

    import src.task_history as th
    from src.ui.main_window import MainWindow
    from src.task_persist import phase_writer

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    th.start_task("t1", "clip.mkv")

    ventana = MainWindow("C:/fake/ffmpeg.exe", {"gpus": []}, {})
    real = th._save_raw
    # Se acepta el trabajo y se rechaza la escritura.
    monkeypatch.setattr(th, "_save_raw", lambda tasks: False)
    phase_writer.note_phase_event("t1", {"id": "mux", "ev": "progress", "pct": 88,
                                        "label": "Finalizing / Mux"})
    try:
        with caplog.at_level(logging.WARNING, logger="src.ui.main_window"):
            t0 = time.perf_counter()
            ventana.close()
            dt = time.perf_counter() - t0

        # 1) Cierra igual, y sin quedarse mirando el reloj. Acotar la espera
        #    no es rendirse: lo que no se escribio sigue pendiente.
        assert dt < 4.0, "el cierre se paró %.1f s en el hilo de la GUI" % dt

        # 2) Y no se pierde calladito. Esto es lo que antes fallaba.
        tarea = [t for t in th._load_raw() if t["task_id"] == "t1"][0]
        assert not tarea.get("phases"), "no puede haber fase si no se escribio"
        assert tarea.get("status") != "success", (
            "un cierre sin sus fases no puede decir que la tarea se guardo")
        assert any("sin escribir" in r.getMessage() for r in caplog.records), (
            "el usuario se queda sin saber que su render no se guardo: %s"
            % [r.getMessage() for r in caplog.records])

        # 3) Y el veredicto es el que vale para contarselo a alguien. Aqui se
        #    separa lo que antes se confundia: ``flush`` dice que al vigilante
        #    no le queda nada en la mano —correcto, porque la fase se dejo de
        #    recordar en vez de reintentarse sola— y ``take_unwritten`` dice que si hay
        #    algo que avisar, porque hay algo que se perdio. Un disco lento no
        #    pierde nada y no llegaria aqui.
        assert phase_writer.flush(timeout=2) is True, (
            "rechazar la escritura no es dejar trabajo pendiente")

        # Y se avisa una sola vez. El cierre de arriba ya se llevo la perdida:
        # la dijo —el warning del paso 2— y la olvido, porque ``take_unwritten``
        # pregunta y olvida a proposito. Sin eso, la misma fase se volvia a
        # anunciar en cada cierre posterior de la aplicacion.
        assert phase_writer.take_unwritten(task_id="t1") is False, (
            "la perdida ya se aviso al cerrar; no se repite")

        # 4) La fase vuelve cuando el render la vuelve a pedir, que es lo
        #    unico que la recupera —igual que la cola— y no un reintento del
        #    vigilante. Medido: un vigilante que reintenta solo se come un
        #    nucleo entero contra un disco que no vuelve.
        monkeypatch.setattr(th, "_save_raw", real)
        phase_writer.note_phase_event("t1", {"id": "mux", "ev": "progress",
                                            "pct": 90})
        assert phase_writer.take_unwritten(task_id="t1") is False, (
            "el siguiente evento de la fase tiene que dejarla como escrita")
        tarea = [t for t in th._load_raw() if t["task_id"] == "t1"][0]
        fases = {p["phase_id"]: p for p in tarea.get("phases", [])}
        assert fases["mux"]["pct"] == 90
    finally:
        # phase_writer es un singleton: lo que queda sin escribir lo hereda
        # el siguiente test. ``take_unwritten`` se lo lleva, asi que no hay que tocar
        # nada privado desde aqui.
        monkeypatch.setattr(th, "_save_raw", real)
        phase_writer.flush(timeout=10)
        phase_writer.take_unwritten()


def _ventana_con_tarea_en_render(qapp, tmp_path, monkeypatch, task_id):
    """MainWindow de verdad, con una tarea a medio render y su tarjeta.

    Los dos call sites de tarea no se pueden probar con el escritor solo:
    lo que tienen que hacer ademas de cerrar en disco es dejar la tarjeta en
    su estado final, y eso solo existe en una ventana de verdad.
    """
    import src.task_history as th
    from src.ui.main_window import MainWindow

    monkeypatch.setattr(th, "_path", lambda: str(tmp_path / "tasks.json"))
    ventana = MainWindow("C:/fake/ffmpeg.exe", {"gpus": []}, {})

    # La ventana marca como "interrupted" lo que encuentra running de una
    # sesion anterior, asi que la tarea se crea despues de construirla.
    th.start_task(task_id, "clip.mkv")
    for tarea in th._load_raw():
        if tarea["task_id"] == task_id:
            tarea["status"] = "running"
            tarea["finished_at"] = None
    th._save_raw(th._load_raw())

    ventana.tasks_panel.get_or_create(task_id, "clip.mkv")
    ventana.tasks_panel._cards[task_id].set_running()
    return ventana


def _poner_tarea_a_render(th, ventana, task_id, nombre):
    """Segunda tarea a mitad de render, para la rama en la que se pierde."""
    th.start_task(task_id, nombre)
    for tarea in th._load_raw():
        if tarea["task_id"] == task_id:
            tarea["status"] = "running"
            tarea["finished_at"] = None
    th._save_raw(th._load_raw())
    ventana.tasks_panel.get_or_create(task_id, nombre)
    ventana.tasks_panel._cards[task_id].set_running()


def _espiar_finish_task(monkeypatch, phase_writer):
    """Anota a quien se le pide cerrar una tarea, sin cambiar el resultado."""
    llamadas = []
    real = phase_writer.finish_task

    def contando(task_id, status):
        llamadas.append((task_id, status))
        return real(task_id, status)

    monkeypatch.setattr(phase_writer, "finish_task", contando)
    return llamadas


def test_al_terminar_un_render_la_tarjeta_llega_a_su_estado_final(
        qapp, tmp_path, monkeypatch, caplog):
    """La tarjeta termina igual se pueda guardar o no: el panel no lleva la cuenta.

    Estos dos call sites no tenian ni un test, y por ahi pasaron las dos
    regresiones de las ultimas pasadas con la suite en verde. La que se
    comprueba aqui es la que mas dolio: poner la tarjeta detras del veredicto
    del escritor dejaba un render que si habia terminado showing "running"
    para el resto de la sesion, con el unico aviso en un log que nadie lee.

    Asi que el panel se mueve como se movia antes de este trabajo, y lo que se
    dice es otra cosa: que el archivo no llego.
    """
    import logging

    import src.task_history as th
    from src.task_persist import phase_writer

    ventana = _ventana_con_tarea_en_render(qapp, tmp_path, monkeypatch, "t1")
    llamadas = _espiar_finish_task(monkeypatch, phase_writer)
    real_save = th._save_raw
    try:
        # --- Rama sana: la tarjeta termina y el archivo tambien.
        phase_writer.note_phase_event("t1", {"id": "probe", "ev": "start"})
        phase_writer.note_phase_event("t1", {"id": "engine-a", "ev": "progress",
                                            "pct": 60})
        phase_writer.note_phase_event("t1", {"id": "mux", "ev": "end"})
        ventana._current_task_id = "t1"
        ventana._mark_task_finished("success")

        tarjeta = ventana.tasks_panel._cards["t1"]
        assert tarjeta._status == "completed", (
            "un render que acaba tiene que verse completado")
        assert tarjeta._status_label.text() == "COMPLETED"
        assert llamadas == [("t1", "success")], (
            "el cierre se pide una vez, y para la tarea que termino: %r" % llamadas)
        assert ventana._current_task_id is None, "la tarea ya no es la actual"

        tarea = [t for t in th._load_raw() if t["task_id"] == "t1"][0]
        assert tarea["status"] == "success"
        assert tarea.get("finished_at"), "el cierre se escribe con su fecha"
        fases = [(p["phase_id"], p["status"]) for p in tarea["phases"]]
        assert fases == [("probe", "pending"), ("engine-a", "running"),
                         ("mux", "done")], "las fases van en su orden: %r" % (fases,)

        # --- Rama que se pierde: la tarjeta termina igual, y se avisa.
        _poner_tarea_a_render(th, ventana, "t2", "otro.mkv")
        caplog.clear()
        monkeypatch.setattr(th, "_save_raw", lambda tasks: False)
        with caplog.at_level(logging.WARNING, logger="src.task_persist"):
            phase_writer.note_phase_event("t2", {"id": "mux", "ev": "end"})
            ventana._current_task_id = "t2"
            ventana._mark_task_finished("success")
        monkeypatch.setattr(th, "_save_raw", real_save)

        tarjeta2 = ventana.tasks_panel._cards["t2"]
        assert tarjeta2._status == "completed", (
            "el panel no se queda en running por un fallo de disco: eso deja "
            "un render terminado pareciendose a uno que sigue")
        assert [r.getMessage() for r in caplog.records], (
            "pero lo que no se guardo se dice")
        tarea2 = [t for t in th._load_raw() if t["task_id"] == "t2"][0]
        assert tarea2["status"] != "success", (
            "el archivo no puede decir success si no se escribio")
    finally:
        monkeypatch.setattr(th, "_save_raw", real_save)
        ventana._current_task_id = None
        phase_writer.take_unwritten()
        phase_writer.flush(timeout=10)


def test_al_terminar_la_vista_previa_se_libera_el_id_y_se_avisa_si_no_hubo_cierre(
        qapp, tmp_path, monkeypatch, caplog):
    """La vista previa cierra igual, y su id se suelta pase lo que pase.

    Es el mismo call site con otro nombre de tarea, y por eso tiene su propio
    test: si se rompiera uno, el otro no se entera. Y aqui el detalle que
    mas se pasa: ``_preview_task_id`` tiene que quedar en None aunque el
    escritor falle, porque si se queda puesto el siguiente preview hereda el
    id de la tarea anterior.
    """
    import logging

    import src.task_history as th
    from src.task_persist import phase_writer

    ventana = _ventana_con_tarea_en_render(qapp, tmp_path, monkeypatch, "pv1")
    llamadas = _espiar_finish_task(monkeypatch, phase_writer)
    real_save = th._save_raw
    try:
        phase_writer.note_phase_event("pv1", {"id": "engine-a", "ev": "progress",
                                             "pct": 55})
        ventana._preview_task_id = "pv1"
        ventana._mark_preview_task_finished("success")

        tarjeta = ventana.tasks_panel._cards["pv1"]
        assert tarjeta._status == "completed"
        assert llamadas == [("pv1", "success")], (
            "el cierre se pide para la tarea de la vista previa: %r" % llamadas)
        assert ventana._preview_task_id is None, "el id se suelta siempre"
        tarea = [t for t in th._load_raw() if t["task_id"] == "pv1"][0]
        assert tarea["status"] == "success"
        assert tarea.get("finished_at")
        assert [p["phase_id"] for p in tarea["phases"]] == ["engine-a"]

        # Rama que se pierde: el id se suelta igual y se avisa.
        _poner_tarea_a_render(th, ventana, "pv2", "otro.mkv")
        caplog.clear()
        monkeypatch.setattr(th, "_save_raw", lambda tasks: False)
        with caplog.at_level(logging.WARNING, logger="src.task_persist"):
            phase_writer.note_phase_event("pv2", {"id": "mux", "ev": "end"})
            ventana._preview_task_id = "pv2"
            ventana._mark_preview_task_finished("success")
        monkeypatch.setattr(th, "_save_raw", real_save)

        assert ventana.tasks_panel._cards["pv2"]._status == "completed"
        assert [r.getMessage() for r in caplog.records], (
            "un cierre que no se pudo escribir se dice")
        assert ventana._preview_task_id is None, (
            "el id se suelta aunque el escritor falle; si no, el siguiente "
            "preview hereda el de la tarea anterior")
        tarea2 = [t for t in th._load_raw() if t["task_id"] == "pv2"][0]
        assert tarea2["status"] != "success"
    finally:
        monkeypatch.setattr(th, "_save_raw", real_save)
        ventana._preview_task_id = None
        phase_writer.take_unwritten()
        phase_writer.flush(timeout=10)


def test_startup_cleanup_removes_staging_left_beside_the_render(tmp_path,
                                                              monkeypatch):
    """El arranque limpia los restos que el usuario ve junto a sus vídeos.

    ``cleanup_stale_staging`` miraba solo %TEMP% mientras el staging se crea
    junto al destino, así que un render interrumpido dejaba su
    ``.draggy-render-*`` en la carpeta de salida para siempre. La ventana ahora
    le pasa esas carpetas (la suya y las de la cola de renders).
    """
    import time as _time

    import src.task_queue as tq
    from src.ui.main_window import MainWindow

    monkeypatch.setattr(tq, "_path", lambda: str(tmp_path / "queue.json"))
    salida = tmp_path / "renders"
    salida.mkdir()
    en_cola_dir = tmp_path / "otra_carpeta"
    en_cola_dir.mkdir()

    def _viejo(path):
        path.write_bytes(b"x")
        os.utime(path, (_time.time() - 7200,) * 2)
        return path

    resto_salida = _viejo(salida / ".draggy-render-interrumpido.mp4")
    resto_cola = _viejo(en_cola_dir / ".drag-audio-interrumpido.m4a")
    tq.enqueue(name="x.mp4", input_path="/in/x.mp4",
               output_path=str(en_cola_dir / "x.mp4"), settings={})

    mw = MainWindow.__new__(MainWindow)
    mw.output_dir = str(salida)
    mw.tasks_panel = type("_Panel", (), {
        "rebuild_queue": lambda self, items: None,
    })()
    mensajes = []
    mw._on_status_message = mensajes.append

    mw._load_task_queue()

    assert not resto_salida.exists(), "no se limpió el resto junto al render"
    assert not resto_cola.exists(), "no se limpió la carpeta de un render en cola"
    assert any("abandoned" in str(m) for m in mensajes), mensajes


def test_worker_reports_the_blocked_chain_reason_to_the_user(tmp_path,
                                                            monkeypatch):
    """Un render bloqueado por un paso IA inutilizable lo dice, con el motivo.

    El pipeline lanza ``AIChainUnusable``; el worker tiene que convertir ese
    fallo en el ``error_message`` que la ventana muestra en el diálogo, con el
    modelo y el tamaño reales, y no en un "Render failed" genérico.
    """
    import src.ui.main_window as mwmod
    from src.processing.pipeline import AIChainUnusable

    monkeypatch.setattr(mwmod, "validate_render_preflight", lambda *a, **k: [])
    monkeypatch.setattr(
        mwmod.CompressionWorker, "_build_ai_chain",
        lambda self, status_cb: ([object()], ["Upscale"]),
    )

    def _blocked(*args, **kwargs):
        raise AIChainUnusable(
            "AI step 'upscale-realesrgan-x4plus' cannot process the 768x576 "
            "frames of this video (Got invalid dimensions: Expected: 64)."
        )

    monkeypatch.setattr(mwmod, "compress_video_with_ai", _blocked)

    entrada = tmp_path / "in.mp4"
    entrada.write_bytes(b"x")
    worker = mwmod.CompressionWorker(
        "ffmpeg", str(entrada), str(tmp_path / "out.mp4"),
        {"codec": "libx264", "audio": "noaudio", "format": "mp4"},
        mode="compress",
        ai_engines={"Upscale": {"engine_id": "upscale-realesrgan-x4plus"}},
    )
    worker.run()

    assert worker.success is False
    assert "upscale-realesrgan-x4plus" in worker.error_message
    assert "768x576" in worker.error_message
    assert "Expected: 64" in worker.error_message

