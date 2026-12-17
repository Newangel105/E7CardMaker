"""Rebuild the tiny x64 CPU kernels using the local Studio LLVM toolkit."""
from pathlib import Path
import subprocess as sp
import os
dll_dir = Path(__file__).parent.resolve()
bin_dir = Path(os.environ.get('E7_LLVM',Path.home()/'.unsloth/studio/unsloth_studio/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin'))
for name in ('fit_score','joint'):
    sp.run([bin_dir/'clang.exe','-O3','-ffast-math','-fno-stack-protector','-ffreestanding','-mavx2','-mfma','-c',f'{name}.c','-o',f'{name}.obj'],check=True,cwd=dll_dir)
    sp.run([bin_dir/'lld-link.exe','/DLL','/NOENTRY','/NODEFAULTLIB','/NOIMPLIB',f'/OUT:{name}.dll',f'{name}.obj'],check=True,cwd=dll_dir)
