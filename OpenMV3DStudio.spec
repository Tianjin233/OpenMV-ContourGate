# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['openmv3d_app.py'],
    pathex=[],
    binaries=[],
    datas=[(name+'.py','.') for name in ('main','geometry','contour_gate_weights','contour_gate_runtime')] + [('models\\board.json', 'models'), ('openmv\\main.py', 'openmv')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='OpenMV3DStudio',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='OpenMV3DStudio',
)
