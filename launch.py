"""E7 Card Studio GUI and isolated renderer entry point."""
import sys,os,traceback,json,time,tempfile
from pathlib import Path
from paths import STATE,LATEST,get_kit,kit_outdated,setup_kit,install_kit,setup_base,base_dir
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='3'
sys.dont_write_bytecode=True
def run_job(filename):
    path=Path(filename)
    with path.with_suffix('.events').open('w',encoding='utf-8',buffering=1) as stream, path.with_suffix('.log').open('w',encoding='utf-8',buffering=1) as errors:
        sys.stdout=stream;sys.stderr=errors
        try:
            from portrait_options import configure
            job=json.loads(path.read_text(encoding='utf-8-sig'))
            configure(job)
            from worker import generate
            generate(job)
            return 0
        except Exception as exc:
            print(json.dumps(dict(error=str(exc)[:650] or type(exc).__name__)),flush=True)
            traceback.print_exc()
            return 1
        finally:sys.stdout=sys.__stdout__;sys.stderr=sys.__stderr__
if __name__=='__main__' and len(sys.argv)==3 and sys.argv[1]=='--run':
    sys.exit(run_job(sys.argv[2]))
from PySide6.QtWidgets import QApplication,QDialog,QVBoxLayout,QLabel,QProgressBar,QPushButton,QMessageBox,QFileDialog
from PySide6.QtCore import QThread,Signal,Qt
class Installer(QThread):
    change=Signal(int,str)
    result=Signal(str)
    def __init__(self,fn):super().__init__();self.fn=fn
    def run(self):
        stamp=0
        def report(n,total,name):
            nonlocal stamp
            if self.isInterruptionRequested():raise InterruptedError('Download stopped. Start setup again to resume.')
            if time.monotonic()-stamp>.2 or n==total:
                self.change.emit(int(n*1000/total),f'{n/1e6:,.0f} / {total/1e6:,.0f} MB   ·   {name}')
                stamp=time.monotonic()
        try:self.fn(report);self.result.emit('')
        except Exception as err:self.result.emit(str(err))
def setup(parent,base=False,upgrade=False):
    if not base:
        msg=QMessageBox(parent)
        if upgrade:
            msg.setWindowTitle('Update the E7 card kit')
            msg.setText(f'E7gear’s kit {LATEST} adds the game’s soft Glow shape.')
            msg.setInformativeText('Cards can then use Glow for soft light, blush and gentle shading. Import those cards with E7ProfileCard '+LATEST+' or later. '
                'Select the original ZIP or download it from github.com/E7gear/e7-profilecard (18.6 MB). Cancel keeps the current kit and its 12 shapes.')
        else:
            msg.setWindowTitle('Install the official E7 card kit')
            msg.setText(f'The renderer needs E7gear’s Windows kit {LATEST}.')
            msg.setInformativeText('Select the original ZIP or download it from github.com/E7gear/e7-profilecard (18.6 MB). The kit is for personal, non-commercial use. Its license is saved with the kit.')
        browse=msg.addButton('Choose ZIP',QMessageBox.ButtonRole.ActionRole)
        get=msg.addButton('Download kit',QMessageBox.ButtonRole.AcceptRole)
        msg.addButton(QMessageBox.StandardButton.Cancel);msg.exec()
        if msg.clickedButton()==browse:
            f,_=QFileDialog.getOpenFileName(parent,'Official E7gear Windows ZIP','','ZIP (*.zip)')
            if not f:return False
            try:install_kit(Path(f));return True
            except Exception as exc:QMessageBox.warning(parent,'Kit verification failed',str(exc));return False
        if msg.clickedButton()!=get:return False
    else:
        yes=QMessageBox.StandardButton.Yes
        if QMessageBox.question(parent,'Set up Qwen4 vision',
            'Download the two original Qwen4 base shards and vision projector from Hugging Face? The files require 29.64 GB and will be checked against SHA-256. The shape-only mode works without this download.\n\n'+str(STATE/'Qwen4'),yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=yes:return False
    class Progress(QDialog):
        def reject(self):
            if th.isRunning():
                th.requestInterruption();stop.setText('Stopping…');stop.setEnabled(False)
            else:super().reject()
    d=Progress(parent);d.setWindowTitle('Preparing local resources');d.setMinimumWidth(520)
    lay=QVBoxLayout(d);lay.setContentsMargins(21,21,21,21)
    status=QLabel('Contacting the official download host…');lay.addWidget(status)
    bar=QProgressBar();bar.setRange(0,1000);bar.setTextVisible(False);lay.addWidget(bar)
    stop=QPushButton('Cancel');stop.clicked.connect(d.reject);lay.addWidget(stop)
    th=Installer(setup_base if base else setup_kit)
    th.change.connect(lambda n,text:(status.setText(text),bar.setValue(n)))
    errors=[];th.result.connect(errors.append);th.finished.connect(d.accept)
    th.start();d.exec();th.wait()
    if not errors or errors[0]:
        QMessageBox.warning(parent,'Setup incomplete',errors[0] if errors else 'Setup interrupted.');return False
    return True
def main():
    app=QApplication(sys.argv);app.setApplicationName('E7 Card Studio');app.setStyle('Fusion')
    app.setStyleSheet((Path(__file__).parent/'style.qss').read_text(encoding='utf-8'))
    if get_kit() is None and not setup(None):return 0
    if kit_outdated():
        # Offer each new kit version once. The current kit keeps working if the user declines.
        seen=STATE/'kit-offer.txt'
        try:offered=seen.read_text(encoding='utf-8').strip()
        except OSError:offered=''
        if offered!=LATEST:
            setup(None,upgrade=True)
            try:STATE.mkdir(parents=True,exist_ok=True);seen.write_text(LATEST,encoding='utf-8')
            except OSError:pass
    from studio import Window
    window=Window(setup)
    window.show()
    if len(sys.argv)>1 and Path(sys.argv[1]).is_file():
        file=Path(sys.argv[1])
        if file.suffix.lower()=='.gguf':window.use_model(file)
        else:window.load(file)
    return app.exec()
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        app=QApplication.instance() or QApplication([])
        QMessageBox.critical(None,'E7 Card Studio could not start',str(exc)[:700])
        raise
