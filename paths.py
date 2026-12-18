"""Find signed-by-digest dependencies. Download only after the user chooses setup."""
import hashlib,io,json,os,shutil,sys,time,urllib.request,urllib.error,zipfile
from pathlib import Path
# v12 defaults (gate passed 18 Dec, D:\EpicSevenAI\PLAN.md section 0): ONE opaque scene colour for the
# background (E7_BG=2) and black/white/grey only for black-and-white pictures (E7_GREY=1). An explicit
# environment value still wins, so benchmarks can run the old rules (E7_BG=1, E7_GREY=0).
os.environ.setdefault('E7_BG','2')
os.environ.setdefault('E7_GREY','1')
APP=Path(__file__).parent.resolve()
STATE=Path(os.environ.get('E7_HOME',str(Path(os.getenv('LOCALAPPDATA',Path.home()))/'E7CardStudio')))
REV='3260a77d6f04ad2a5b227b1915b6a1d148140fad'
BASE_URL='https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/'+REV+'/'
HF=Path(os.getenv('HF_HUB_CACHE',Path(os.getenv('HF_HOME',Path.home()/'.cache/huggingface'))/'hub'))
CACHE=HF/'models--unsloth--Qwen4-35B-A3B-GGUF'/'snapshots'/REV
ENTRIES=json.loads((APP/'upstream.json').read_text(encoding='utf-8'))
KIT_FILE='E7ProfileCard-Windows.zip'
# Verified official kits, newest first. v2026.12.17.1 adds the soft "glow" shape.
KITS=json.loads((APP/'kit.sha.json').read_text())
LATEST=next(iter(KITS))
def kit_url(version):
    return f'https://github.com/E7gear/e7-profilecard/releases/download/{version}/{KIT_FILE}'
def kit_version(p):
    """The verified kit version stored in folder p, or None."""
    for version,info in KITS.items():
        try:
            ok=all((p/k).is_file() and hashlib.sha256((p/k).read_bytes()).hexdigest() in
                   ({v,info.get('card_py_alternate')} if k=='card.py' else {v}) for k,v in info['files'].items())
        except OSError:ok=False
        if ok:return version
    return None
def valid_kit(p):
    return kit_version(p) is not None
def get_kit():
    paths=[STATE/'kit',APP/'kit_en']
    if not getattr(sys,'frozen',False):
        # Development checkouts only. A packaged app uses its own verified install.
        paths+=[Path('D:/EpicSevenAI/kit_v2026.12.17.1/kit_en'),Path('D:/EpicSevenAI/kit_extracted/kit_en')]
    if os.getenv('E7_KIT'):return Path(os.environ['E7_KIT']) if valid_kit(Path(os.environ['E7_KIT'])) else None
    found=[(list(KITS).index(v),i,p) for i,p in enumerate(paths) for v in [kit_version(p)] if v]
    return min(found)[2] if found else None
def kit_outdated():
    p=get_kit()
    return p is not None and kit_version(p)!=LATEST
def base_dir():
    places=[CACHE,STATE/'Qwen4'/REV,APP/'Qwen4',Path(sys.executable).parent/'Qwen4']
    if os.getenv('E7_BASE'):places.insert(0,Path(os.environ['E7_BASE']))
    return next((d for d in places if all((d/k).is_file() and (d/k).stat().st_size==sz for k,sz,_ in ENTRIES)),None)
def download(url,dst,size,digest,progress):
    dst.parent.mkdir(exist_ok=True,parents=True)
    def matches(p):
        if not p.is_file() or p.stat().st_size!=size:return False
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==digest
    if matches(dst):
        progress(size,size,'Already installed')
        return
    partial=dst.with_suffix(dst.suffix+'.part')
    for attempt in range(4):
        received=partial.stat().st_size if partial.exists() else 0
        if received==size and matches(partial):break
        if received>=size:received=0
        headers={'User-Agent':'E7CardStudio/2.0','Accept-Encoding':'identity'}
        if received:headers['Range']=f'bytes={received}-'
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=45) as res:
                if not res.geturl().startswith('https://'):raise ValueError('Insecure download redirect')
                if res.status==200:received=0
                elif res.status!=206 or not res.headers.get('Content-Range','').startswith(f'bytes {received}-'):
                    raise ValueError('Invalid range response')
                with partial.open('ab' if received else 'wb') as out:
                    while True:
                        block=res.read(2*1024*1024)
                        if not block:break
                        received+=len(block)
                        if received>size:raise ValueError('Unexpected download size')
                        out.write(block)
                        progress(received,size,dst.name)
            if received==size:break
        except (urllib.error.URLError,TimeoutError,ConnectionError):
            if attempt==3:raise
            time.sleep(2**attempt)
    progress(size,size,'Checking SHA-256 for '+dst.name)
    if not matches(partial):raise ValueError('Incomplete download or checksum mismatch. The file was not installed.')
    partial.replace(dst)
def setup_base(progress):
    folder=STATE/'Qwen4'/REV;folder.mkdir(parents=True,exist_ok=True)
    required=sum(sz for k,sz,_ in ENTRIES)-sum(min(sz,p.stat().st_size) for k,sz,_ in ENTRIES for p in [folder/k,folder/(k+'.part')] if p.is_file())
    if shutil.disk_usage(folder).free<required+1024**3:raise OSError('Insufficient disk space. Allow at least 31 GB for Qwen4.')
    total=sum(sz for k,sz,_ in ENTRIES);done=0
    for k,sz,sha in ENTRIES:
        download(BASE_URL+k,folder/k,sz,sha,lambda n,s,msg:progress(done+n,total,msg))
        done+=sz
    if base_dir() is None:raise RuntimeError('Model setup incomplete.')
def install_kit(path):
    size=path.stat().st_size
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    version=next((v for v,info in KITS.items() if info['zip_size']==size and info['zip_sha256']==digest),None)
    if version is None:
        raise ValueError('Select an unmodified E7gear Windows ZIP: '+' or '.join(KITS)+'.')
    with zipfile.ZipFile(path) as archive:
        inner=archive.read('E7ProfileCard/_internal/res/en/kit/E7_ProfileCard_Kit_EN.zip')
        license_text=archive.read('E7ProfileCard/_internal/res/LICENSE.txt')
    folder=STATE/'kit'
    staged={}
    with zipfile.ZipFile(io.BytesIO(inner)) as z:
        for name,digest in KITS[version]['files'].items():
            b=z.read(name)
            if hashlib.sha256(b).hexdigest()!=digest:raise ValueError('Unexpected official kit content')
            staged[name]=b
    # Write only after every file verified, so a failed install never mixes versions.
    for name,b in staged.items():
        f=folder/name;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b)
    (folder/'LICENSE.txt').write_bytes(license_text)
    if kit_version(folder)!=version:raise ValueError('Unable to verify kit files.')
    return version
def setup_kit(progress):
    target=STATE/(LATEST+'-'+KIT_FILE)
    info=KITS[LATEST]
    download(kit_url(LATEST),target,info['zip_size'],info['zip_sha256'],progress)
    install_kit(target)
