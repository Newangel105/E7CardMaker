"""Build the portable Windows x64 folder. Requires Python 3.12 and the listed dependencies."""
import subprocess,sys,os,shutil,hashlib
from pathlib import Path
src=Path(__file__).parent.resolve()
os.chdir(src)
ll=Path(os.environ.get('E7_LLAMA',str(Path.home()/'.unsloth/llama.cpp')))
rt=ll/'build/bin/Release'
dest=src/'work'/'build'
dest.mkdir(exist_ok=True,parents=True)
model=src/'models'/'E7-Portrait-Qwen4-v2.gguf'
assert model.is_file()
args=[sys.executable,'-m','PyInstaller','--onedir','--windowed','--noupx','--log-level','WARN','--name','E7 Card Studio','--icon',str(src/'app.ico'),
      '--specpath',str(dest),'--workpath',str(dest/'obj'),'--distpath',str(src/os.getenv('E7_DIST','Studio-v11')),
      '--exclude-module','tkinter','--exclude-module','PySide6.QtWebEngineCore',
      '--exclude-module','PySide6.QtQml','--exclude-module','PySide6.QtQuick','--exclude-module','matplotlib',
      '--exclude-module','PySide6.QtOpenGLWidgets','--hidden-import','decimal','--hidden-import','csv','--hidden-import','argparse',
      '--hidden-import','PIL.WebPImagePlugin','--hidden-import','PIL.PngImagePlugin','--hidden-import','PIL.JpegImagePlugin']
for item in ['style.qss','fit_score.dll','joint.dll','kit.sha.json','upstream.json','quality-rules.json']:
    args+=['--add-data',str(src/item)+';.']
args+=['--add-data',str(model)+';models']
if (src/'landmark-deps').is_dir():
    args+=['--paths',str(src/'landmark-deps')]
    os.environ['PYTHONPATH']=str(src/'landmark-deps')+os.pathsep+os.environ.get('PYTHONPATH','')
args+=['--hidden-import','onnxruntime','--collect-binaries','onnxruntime']
for lib in ['onnxruntime.quantization','onnx','torch','scipy','pandas','sympy']:
    args+=['--exclude-module',lib]
sys.path.insert(0,str(src))
from parts import MODEL as PARTS_MODEL  # the body-part map the app loads (parts.py)
for f in ['face-v11.onnx','landmarks-w18.onnx','layer-retention-v1.json','birefnet-toonout.onnx',PARTS_MODEL]:
    args+=['--add-data',str(src/'models'/f)+';models']
for name in ['llama.dll','mtmd.dll','ggml.dll','ggml-base.dll','ggml-cpu-haswell.dll']:
    file=rt/name
    assert file.is_file(),file
    args+=['--add-data',str(file)+';runtime']
args.append(str(src/'launch.py'))
subprocess.run(args,check=True)
d=src/os.getenv('E7_DIST','Studio-v11')/'E7 Card Studio'
shutil.copyfile(src/'quality-rules.json',d/'quality-rules.json')
shutil.copyfile(ll/'LICENSE',d/'llama-license.txt')
assert (d/'E7 Card Studio.exe').exists()
print('Built',d)
