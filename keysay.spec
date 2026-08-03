# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for keysay macOS .app bundle."""

import os
import sys

block_cipher = None

# Find MLX metallib (required for Metal GPU operations)
from PyInstaller.utils.hooks import collect_submodules
import importlib.util

# mlx_lm and mlx_vlm resolve model architectures at runtime via importlib, keyed
# on config.json's model_type. PyInstaller cannot trace that, so without an
# explicit sweep the bundle ships zero model modules and every load fails with
# "Model type <x> not supported" — even though the top-level package is present.
# mlx_lm also resolves tool parsers and tokenizer helpers dynamically, not just
# models — collecting only mlx_lm.models missed mlx_lm.tool_parsers.
dynamic_hidden = (
    collect_submodules('mlx_lm')
    + collect_submodules('mlx_vlm.models')
    + collect_submodules('mlx_audio.stt')
    + collect_submodules('mlx_audio.codec')
)

# transformers resolves model classes by name at runtime. Collecting all of
# transformers.models would add 2275 modules for architectures keysay never
# touches, so take only the families it actually loads. Anything missed now
# surfaces by name in the pill tooltip rather than as a silent hang.
for _family in ('qwen3_asr', 'qwen3', 'qwen2', 'qwen2_audio', 'whisper'):
    try:
        dynamic_hidden += collect_submodules(f'transformers.models.{_family}')
    except Exception:
        pass

# soundfile is a ctypes wrapper around libsndfile. The .dylib lives in a data
# directory and is loaded by path at runtime, so nothing in the import graph
# points at it — collect_dynamic_libs skips it because soundfile is a module
# rather than a package. Locate it explicitly.
sf_binaries = []
_sf = importlib.util.find_spec('soundfile')
if _sf and _sf.origin:
    _sf_data = os.path.join(os.path.dirname(_sf.origin), '_soundfile_data')
    if os.path.isdir(_sf_data):
        for f in os.listdir(_sf_data):
            if f.endswith('.dylib'):
                sf_binaries.append((os.path.join(_sf_data, f),
                                    os.path.join('_soundfile_data')))

mlx_spec = importlib.util.find_spec('mlx')
mlx_datas = []
mlx_binaries = []
if mlx_spec and mlx_spec.submodule_search_locations:
    mlx_dir = mlx_spec.submodule_search_locations[0]
    mlx_lib_dir = os.path.join(mlx_dir, 'lib')
    if os.path.isdir(mlx_lib_dir):
        # Collect everything in mlx/lib, not just the metallib. libmlx.dylib
        # loads libjaccl.dylib through @rpath, which PyInstaller's binary scan
        # does not follow — the app then dies at import with
        # "Library not loaded: @rpath/libjaccl.dylib" and the pill sits in
        # 'loading' forever, because the ASR thread failed one second in.
        for f in os.listdir(mlx_lib_dir):
            if f.endswith('.metallib'):
                # Metal shaders are data — loaded by path, never linked.
                mlx_datas.append((os.path.join(mlx_lib_dir, f), os.path.join('mlx', 'lib')))
            elif f.endswith('.dylib'):
                # Ship dylibs as BINARIES, not datas. PyInstaller de-duplicates
                # binaries against what its dependency scan already collected;
                # copying them as datas produced a second libmlx.dylib, and two
                # MLX runtimes have separate stream registries — transcription
                # then failed with "There is no Stream(gpu, 1) in current
                # thread" because the stream was created in the other copy.
                mlx_binaries.append((os.path.join(mlx_lib_dir, f), os.path.join('mlx', 'lib')))

# mlx_audio ships non-Python assets (mel filterbanks, tokenizer tables) that the
# import graph does not reference — they are opened by path at runtime.
asr_spec = importlib.util.find_spec('mlx_audio')
asr_datas = []
if asr_spec and asr_spec.submodule_search_locations:
    asr_dir = asr_spec.submodule_search_locations[0]
    for root, _dirs, files in os.walk(asr_dir):
        for f in files:
            if f.endswith(('.npz', '.json', '.txt', '.tiktoken', '.model', '.bin')):
                src = os.path.join(root, f)
                rel = os.path.relpath(root, os.path.dirname(asr_dir))
                asr_datas.append((src, rel))

# Find font files
font_dir = os.path.join('keysay', 'ui', 'fonts')
font_datas = []
if os.path.isdir(font_dir):
    for f in os.listdir(font_dir):
        if f.endswith('.ttf'):
            font_datas.append((os.path.join(font_dir, f), os.path.join('keysay', 'ui', 'fonts')))

a = Analysis(
    ['keysay/__main__.py'],
    pathex=[],
    binaries=sf_binaries + mlx_binaries,
    datas=[
        ('keysay/ui/icon.png', 'keysay/ui'),
        ('keysay/ui/icon_256.png', 'keysay/ui'),
        ('keysay/ui/icon.icns', 'keysay/ui'),
    ] + font_datas + mlx_datas + asr_datas,
    hiddenimports=[
        'keysay',
        'keysay.app',
        'keysay.config',
        'keysay.history',
        'keysay.models',
        'keysay.relaunch',
        'keysay.screenshot',
        # Imported inside main() before anything else; if the freeze misses it
        # the guard raises at startup instead of preventing a second instance.
        'keysay.single_instance',
        'keysay.asr',
        'keysay.asr.engine',
        'keysay.audio',
        'keysay.audio.recorder',
        'keysay.hotkey',
        'keysay.hotkey.cgevent_listener',
        'keysay.llm',
        'keysay.llm._patches',
        'keysay.llm.context_extractor',
        'keysay.llm.corrector',
        'keysay.llm.presets',
        'keysay.paste',
        'keysay.paste.paster',
        # Reached only through imports inside functions (app.py starts the
        # watcher lazily, paster records the capture lazily). Static analysis
        # does find them today — verified by reading the PYZ of a build — but a
        # missing one here would take out auto-learn's diagnostics, which are
        # the only evidence we have that any of it ran.
        'keysay.autolearn',
        'keysay.autolearn.ax',
        'keysay.autolearn.commit',
        'keysay.autolearn.diag',
        'keysay.autolearn.journal',
        'keysay.autolearn.learner',
        'keysay.autolearn.watcher',
        'keysay.ui',
        'keysay.ui.theme',
        'keysay.ui.pill',
        'keysay.ui.tray',
        'keysay.ui.settings_window',
        'keysay.ui.permissions_dialog',
        'PyQt6',
        'PyQt6.QtCore',
        'PyQt6.QtGui',
        'PyQt6.QtWidgets',
        'PyQt6.sip',
        'sounddevice',
        '_sounddevice_data',
        'soundfile',
        'numpy',
        'mlx',
        'mlx._reprlib_fix',
        'mlx.core',
        'mlx.nn',
        'mlx_audio',
        'mlx_audio.stt',
        'mlx_vlm',
        'mlx_lm',
        'transformers',
        'huggingface_hub',
        'safetensors',
        'tokenizers',
        'objc',
        'AppKit',
        'Quartz',
        'ApplicationServices',
        'Cocoa',
        'Foundation',
        '_soundfile',
        'cffi',
    ] + dynamic_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'torch',
        'tensorflow',
        'jax',
        'torchaudio',
        'torchvision',
        'matplotlib',
        'scipy',
        'pandas',
        'IPython',
        'jupyter',
        'notebook',
        'pytest',
        'tkinter',
    ],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='keysay',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='keysay/ui/icon.icns',
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name='keysay',
)

app = BUNDLE(
    coll,
    name='keysay.app',
    icon='keysay/ui/icon.icns',
    bundle_identifier='com.keysay.app',
    info_plist={
        'CFBundleName': 'keysay',
        'CFBundleDisplayName': 'keysay',
        'CFBundleVersion': '0.1.0',
        'CFBundleShortVersionString': '0.1.0',
        'LSUIElement': False,
        'NSMicrophoneUsageDescription': 'keysay needs microphone access for speech-to-text.',
        'NSAccessibilityUsageDescription': 'keysay needs accessibility for global hotkeys and text pasting.',
        'NSHighResolutionCapable': True,
    },
)
