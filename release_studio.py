"""Assemble local artifacts. Only approved application and notice files are staged."""
import zipfile,shutil,hashlib,sys,importlib.metadata as md
from pathlib import Path
src=Path(__file__).parent.resolve()
import os
build=src/os.getenv('E7_DIST','Studio-v11')/'E7 Card Studio'
assert (build/'E7 Card Studio.exe').is_file()
# Each release goes to its own folder so earlier zips are never overwritten.
dist=src/'Releases'/os.getenv('E7_RELEASE','v11-preview');dist.mkdir(exist_ok=True,parents=True)
license_dir=build/'licenses'
license_dir.mkdir(exist_ok=True)
def copy(path,p):
    p.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(path,p)
def digest(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
for name in ['README.md','NOTICES.md','MODEL.md','Apache-2.0.txt','GPL-3.0.txt','upstream.json']:
    copy(src/name,build/name)
copy(src/'hysts-license.txt',license_dir/'hysts-MIT.txt')
mit=(src/'hysts-license.txt').read_text(encoding='utf-8')
(license_dir/'deepghs-MIT.txt').write_text('DeepGHS anime_face_detection\nhttps://huggingface.co/deepghs/anime_face_detection\n\nMIT License\n\n'+mit[mit.index('Permission is hereby granted'):],encoding='utf-8')
for name in ['LICENSE','ThirdPartyNotices.txt']:
    copy(src/'landmark-deps/onnxruntime'/name,license_dir/('ONNX-Runtime-'+name))
copy(Path(sys.base_prefix)/'LICENSE.txt',license_dir/'Python.txt')
for package in ['numpy','Pillow','pyinstaller','pynput']:
    d=md.distribution(package)
    for f in d.files:
        if '.dist-info/licenses/' not in str(f) or f.suffix=='.pyc':continue
        rel=str(f).split('.dist-info/licenses/')[1]
        if package=='pynput':
            if rel.endswith('COPYING.LGPL'):copy(d.locate_file(f),build/'LGPL-3.0.txt')
        else:copy(d.locate_file(f),license_dir/package/rel)
models=build/'_internal/models'
model=models/'E7-Portrait-Qwen4-v2.gguf'
assert digest(model)=='64e010ebfba39f090478f95cfd62f2721ba564f15fb424917a115ce6a447ce09'
from parts import MODEL as PARTS_MODEL
expected={model.name,'face-v11.onnx','landmarks-w18.onnx','layer-retention-v1.json','birefnet-toonout.onnx',PARTS_MODEL}
assert {p.name for p in models.iterdir()}==expected, 'Verify the packaged model manifest against build_windows.py'
(build/'models.sha256').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in sorted(models.iterdir())))
copy(model,dist/model.name)
runtime_zip=dist/'E7-Card-Studio-Windows-x64.zip'
source_zip=dist/'E7-Card-Studio-Source.zip'
files='''launch.py studio.py ui_parts.py portrait_options.py style.qss app.ico paths.py kit.sha.json upstream.json common.py worker.py directions.py planner.py landmarks.py construct.py fit.py fit_score.c joint.c joint.py character.py parts.py reallocate.py flatten.py sky_gaps.py scene_planes.py plane_review.py iris_colour.py form_candidates.py bigforms.py scene_tests.py fit_build.py fit_tests.py e7runtime.py vision.py proposal.py bundle.py build_windows.py release_studio.py requirements.txt README.md NOTICES.md MODEL.md planner_tests.py underpaint.py planes.py strokes.py polish.py outline.py surface.py economy.py materials.py sketch.py critic.py convert_landmarks.py retention.py train_retention.py models/layer-retention-v1.json models/retention-metrics.json judging.py quality-rules.json review_agents.py surface_agent.py contour_agent.py paint_agent.py lines_agent.py'''.split()
with zipfile.ZipFile(source_zip,'w',zipfile.ZIP_DEFLATED) as z:
    for name in files:
        p=src/name
        z.write(p,'E7-Card-Studio/'+name)
    for f in [build/'models.sha256',build/'llama-license.txt',build/'GPL-3.0.txt',build/'LGPL-3.0.txt',build/'Apache-2.0.txt',*license_dir.rglob('*')]:
        if f.is_file():z.write(f,'E7-Card-Studio/'+f.relative_to(build).as_posix())
with zipfile.ZipFile(runtime_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in sorted(build.rglob('*')):
        if not p.is_file():continue
        assert p.suffix.lower() not in {'.jpg','.jpeg','.png','.webp','.log','.events','.mp4','.safetensors'},p
        assert p.name not in {'card.py','render.py','card.json','layers.csv','preferences.json'},p
        z.write(p,p.relative_to(build.parent))
for f in [runtime_zip,source_zip]:
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
        print(f.name,len(z.namelist()),f.stat().st_size)
(dist/'SHA256SUMS.txt').write_text(''.join(f'{digest(f)}  {f.name}\n' for f in [runtime_zip,source_zip,dist/model.name]))
