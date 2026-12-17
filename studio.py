from ui_parts import *
from paths import APP,STATE,base_dir
from bundle import Bundle,DEFAULT
from common import read_image,card
import sys,os,json,tempfile,shutil,hashlib
from pathlib import Path
from PySide6.QtCore import QProcess,QTimer,QUrl
from PySide6.QtGui import QDesktopServices,QFontMetrics
from portrait_options import OPTIONS, normalize, seed_value
from PySide6.QtWidgets import QMainWindow,QCheckBox,QLineEdit,QFileDialog,QMessageBox,QProgressBar,QSpinBox,QSlider,QDialog,QScrollArea
class Window(QMainWindow):
    def __init__(self,setup):
        super().__init__()
        self.setWindowTitle('E7 Card Studio   ·   Portrait planner v11 preview');self.setWindowIcon(QIcon(mark(64)))
        self.resize(1240,828);self.setMinimumSize(984,690)
        self.setup=setup;self.source=None;self.result=None;self.process=None;self.initial=None
        self.model=DEFAULT;self.model_name='E7 Portrait v2';self.qwen=base_dir() is not None
        self.folder=Path.home()/'Pictures'/'E7 Cards';self.pending=None;self.dialogs=[]
        self.options=normalize({})
        self.seed=42
        self.settings=STATE/'preferences.json'
        try:
            config=json.loads(self.settings.read_text(encoding='utf-8'))
            self.options=normalize(config.get('portrait_options'))
            self.seed=seed_value(config.get('seed'))
            p=Path(config['model'])
            if p.is_file():self.model_name=Bundle(p).name;self.model=p
            self.folder=Path(config['exports'])
        except Exception:pass
        main=QWidget();main.setObjectName('window');self.setCentralWidget(main)
        root=box(main,0,0)
        head=QFrame();head.setObjectName('top');head.setFixedHeight(72)
        header=box(head,0,12,True);header.setContentsMargins(23,0,24,0)
        logo=QLabel();logo.setPixmap(mark(35));header.addWidget(logo)
        header.addWidget(label('E7 Card Studio','brand'))
        header.addSpacing(8);self.badge=label('●  v11 preview','badge');self.badge.setFixedHeight(27);header.addWidget(self.badge)
        header.addStretch()
        self.portraitButton=button('Portrait options',self.portrait_options)
        self.refresh_options()
        header.addWidget(self.portraitButton)
        self.refine=button('Refine card…',self.import_card);header.addWidget(self.refine)
        self.showFolder=button('Open exports',self.open_folder);header.addWidget(self.showFolder)
        root.addWidget(head)
        horizontal=box(space=0,hor=True);root.addLayout(horizontal,1)
        side=QFrame();side.setObjectName('side');side.setFixedWidth(286);horizontal.addWidget(side)
        panel=box(side,0,8);panel.setContentsMargins(21,20,21,22)
        def pair(a,b):
            r=box(hor=True);r.addWidget(a);r.addStretch();r.addWidget(b);panel.addLayout(r)
        self.importer=button('Import model',self.import_model,'tiny')
        pair(label('MODEL','caption'),self.importer)
        self.current=label(self.model_name,'heading');self.current.setToolTip(str(self.model));panel.addWidget(self.current)
        self.modelStatus=label('','quiet');panel.addWidget(self.modelStatus)
        self.mode=Combo()
        self.mode.addItem('Qwen4 + shape model','auto')
        self.mode.addItem('Shape model only','detail')
        self.mode.addItem('Mark the eyes manually','manual')
        self.mode.setCurrentIndex(0 if self.qwen else 1);self.mode.currentIndexChanged.connect(self.mode_changed)
        panel.addWidget(self.mode)
        self.installer=button('Set up Qwen4…',self.install_base,'tiny');panel.addWidget(self.installer)
        self.refresh_model()
        panel.addSpacing(5);panel.addWidget(line());panel.addSpacing(4)
        self.faceFrame=button('Frame face',lambda:self.action(frame=True),'tiny')
        self.faceFrame.setToolTip('Zoom and center on the main face. Reset restores the original crop.')
        pair(label('REFERENCE','caption'),self.faceFrame)
        self.browse=button('Choose image…',self.pick);panel.addWidget(self.browse)
        self.zoomTitle=label('Zoom   100%','label');self.reset=button('Reset',self.reset_crop,'tiny')
        pair(self.zoomTitle,self.reset)
        self.slider=QSlider(Qt.Orientation.Horizontal);self.slider.setRange(100,380);self.slider.setValue(100);self.slider.valueChanged.connect(self.set_zoom)
        panel.addWidget(self.slider)
        panel.addSpacing(6);panel.addWidget(line());panel.addSpacing(4)
        panel.addWidget(label('CONSTRUCTION','caption'))
        r=box(hor=True)
        a=box(space=5);a.addWidget(label('Quality','label'))
        self.quality=Combo()
        for k in ['Draft','Balanced','Fine']:self.quality.addItem(k,k.lower())
        self.quality.setCurrentIndex(1);a.addWidget(self.quality);r.addLayout(a,3)
        b=box(space=5);b.addWidget(label('Layers','label'));self.limit=QSpinBox();self.limit.setRange(1,130);self.limit.setValue(130);self.limit.setMinimumWidth(80)
        b.addWidget(self.limit);r.addLayout(b,2);panel.addLayout(r)
        self.clear=button('Remove starting card',self.clear_card,'tiny');self.clear.hide();panel.addWidget(self.clear)
        panel.addSpacing(3)
        panel.addWidget(label('Save new cards in','label'))
        self.destination=button('',self.choose_folder,'folder');self.name_folder();panel.addWidget(self.destination)
        panel.addStretch(1)
        self.status=label('Choose a reference to begin.','muted',True);self.status.setMinimumHeight(36)
        panel.addWidget(self.status)
        self.progress=QProgressBar();self.progress.setRange(0,1000);self.progress.setValue(0);self.progress.setTextVisible(False);panel.addWidget(self.progress)
        self.generate=button('Generate card',self.action,'primary');self.generate.setMinimumHeight(46);self.generate.setEnabled(False);panel.addWidget(self.generate)
        work=box(space=12);work.setContentsMargins(20,20,20,17);horizontal.addLayout(work,1)
        row=box(space=12,hor=True)
        row.addWidget(label('Art direction','label'))
        self.direction=QLineEdit();self.direction.setMaxLength(240)
        self.direction.setPlaceholderText('Optional   ·   e.g. “Ignore lightning, focus on eyes and hair”')
        self.direction.setToolTip('Leave blank for the automatic portrait plan. Keywords include eyes, hair, background, lightning, face, skin and silhouette.')
        self.direction.textChanged.connect(self.guidance);row.addWidget(self.direction,1)
        self.sketchButton=button('Sketch',self.show_sketch)
        self.sketchButton.setToolTip('Inspect the contour guide before generation. It costs no card layers.')
        row.addWidget(self.sketchButton)
        self.checkStages=button('View stages',self.show_stages);self.checkStages.setEnabled(False);row.addWidget(self.checkStages)
        work.addLayout(row)
        panes=box(space=16,hor=True)
        l,self.left,self.ltag,self.lnote=pane(True);r,self.right,self.rtag,self.rnote=pane(False)
        panes.addWidget(l,1);panes.addWidget(r,1);work.addLayout(panes,1)
        foot=box(space=10,hor=True)
        self.summary=label('Local export   ·   card.json, layers.csv and PNG previews','muted');self.summary.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        foot.addWidget(self.summary,1)
        self.openReview=button('Review',self.review_card);self.openReview.setToolTip('Inspect seams, missing contours and likely layer numbers');self.openReview.setEnabled(False);foot.addWidget(self.openReview)
        self.openLast=button('View files',self.open_last);self.openLast.setEnabled(False);foot.addWidget(self.openLast);work.addLayout(foot)
        self.left.clicked.connect(self.pick);self.left.dropped.connect(self.load)
        self.left.zoomRequested.connect(lambda d:self.slider.setValue(self.slider.value()+d))
        self.left.focusChanged.connect(self.mark);self.left.reframed.connect(self.reframed)
        self.right.clicked.connect(self.view_card)
        self.controls=[self.portraitButton,self.sketchButton,self.faceFrame,self.direction,self.refine,self.importer,self.installer,self.mode,self.browse,self.reset,self.slider,self.quality,self.limit,self.clear,self.destination]
        self.timer=QTimer(self);self.timer.setInterval(145);self.timer.timeout.connect(self.receive)
        self.update_input()
    def guidance(self,text):
        from directions import summary,interpret
        advice=summary(interpret(text))
        hint=advice or ('No matching keywords. Using the automatic portrait plan.' if text.strip() else 'Automatic portrait plan   ·   Face, hair and silhouette first')
        self.summary.setText(hint);self.summary.setToolTip(hint)
    def show_sketch(self):
        if not self.source:return
        from common import crop
        from sketch import sketch
        im=crop(self.left.image,self.left.zoom,self.left.ax,self.left.ay)
        from directions import interpret,effects
        if 'lightning' in interpret(self.direction.text())['skip']:im=effects(im)[0]
        guide,_=sketch(im)
        dlg=QDialog(self);dlg.setWindowTitle('Construction sketch')
        body=box(dlg,16,10)
        body.addWidget(label('Whole composition','heading'))
        body.addWidget(label('Contour guide   ·   Uses 0 card layers','muted'))
        sheets=box(space=12,hor=True)
        for picture in (im,guide):
            item=QLabel();item.setPixmap(pixmap(picture.resize((357,527))))
            sheets.addWidget(item)
        body.addLayout(sheets)
        done=button('Back to card',dlg.accept,'primary');body.addWidget(done)
        dlg.exec()
    def show_stages(self):
        if self.result:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result/'stages.png')))
    def refresh_model(self):
        self.modelStatus.setText('Qwen4 base and projector found' if self.qwen else 'Local shape model available')
        self.installer.setVisible(not self.qwen)
    def install_base(self):
        if self.setup(self,True):
            self.qwen=base_dir() is not None;self.refresh_model()
            if self.qwen:self.mode.setCurrentIndex(0)
    def mode_changed(self):
        if self.mode.currentData()=='auto' and not self.qwen:
            self.install_base()
            if not self.qwen:self.mode.setCurrentIndex(1)
        if self.mode.currentData()!='manual':
            self.left.mark=None;self.left.update()
        elif self.left.mark is None:self.status.setText('Double-click between the eyes on the reference.')
        self.update_input()
    def update_input(self):
        if self.process:return
        enabled=self.source is not None
        for w in [self.sketchButton,self.faceFrame,self.slider,self.reset,self.refine]:w.setEnabled(enabled)
        self.generate.setEnabled(enabled and (self.mode.currentData()!='manual' or self.left.mark is not None))
    def mark(self,x,y):
        self.mode.setCurrentIndex(2);self.status.setText('Eye priority marked. Ready to generate.');self.update_input()
    def name_folder(self):
        self.destination.setText(QFontMetrics(self.destination.font()).elidedText(str(self.folder),Qt.TextElideMode.ElideMiddle,215))
        self.destination.setToolTip(str(self.folder))
    def refresh_options(self):
        names=[name for key,name,_ in OPTIONS if self.options[key]]
        suffix='  ·  '+str(len(names)) if names else ''
        self.portraitButton.setText('Portrait options'+suffix)
        self.portraitButton.setToolTip('\n'.join(names+[f'Seed {self.seed}']))

    def portrait_options(self):
        dlg=QDialog(self)
        dlg.setWindowTitle('Portrait options')
        dlg.setFixedWidth(490)
        layout=box(dlg,20,10)
        layout.addWidget(label('Experimental options','heading'))
        layout.addWidget(label('For new portraits with at least 35 layers. Leave these off for the standard planner.','muted',True))
        fields={}
        for key,title,hint in OPTIONS:
            layout.addWidget(line())
            item=QCheckBox(title)
            item.setObjectName(key)
            item.setChecked(self.options[key])
            fields[key]=item
            layout.addWidget(item)
            desc=label(hint,'muted',True)
            desc.setContentsMargins(23,0,0,0)
            layout.addWidget(desc)
        layout.addWidget(line())
        row=box(hor=True)
        seed=QSpinBox()
        seed.setObjectName('seed')
        seed.setRange(0,2147483647)
        seed.setValue(self.seed)
        seed.setMinimumWidth(146)
        row.addWidget(label('Generation seed','label'))
        row.addStretch()
        row.addWidget(seed)
        layout.addLayout(row)
        layout.addWidget(label('Change the seed to try a different arrangement. The standard seed is 42.','muted',True))
        layout.addSpacing(6)
        row=box(hor=True)
        def reset():
            for field in fields.values():field.setChecked(False)
            seed.setValue(42)
        row.addWidget(button('Reset',reset,'tiny'))
        row.addStretch()
        row.addWidget(button('Cancel',dlg.reject))
        save=button('Save options',dlg.accept,'primary')
        save.setDefault(True)
        row.addWidget(save)
        layout.addLayout(row)
        if dlg.exec()==QDialog.DialogCode.Accepted:
            self.options={key:item.isChecked() for key,item in fields.items()}
            self.seed=seed.value()
            self.refresh_options()
            self.remember()

    def remember(self):
        try:
            STATE.mkdir(parents=True,exist_ok=True)
            self.settings.write_text(json.dumps(dict(model=str(self.model),exports=str(self.folder),portrait_options=self.options,seed=self.seed)),encoding='utf-8')
        except OSError as exc:self.summary.setText('Session only. Preferences could not be saved.')
    def choose_folder(self):
        d=QFileDialog.getExistingDirectory(self,'Save card folders in',str(self.folder))
        if d:self.folder=Path(d);self.remember();self.name_folder()
    def import_model(self):
        f,_=QFileDialog.getOpenFileName(self,'Import an E7 Portrait adapter',str(self.model.parent),'E7 Portrait model (*.gguf)')
        if f:self.use_model(Path(f))
    def use_model(self,f):
        try:
            model=Bundle(f)
            folder=STATE/'models';folder.mkdir(parents=True,exist_ok=True)
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            target=folder/(digest[:20]+'.gguf')
            if not target.is_file():shutil.copyfile(f,target)
            if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise ValueError('Saved model failed verification.')
            self.model=target;self.model_name=model.name;self.current.setText(model.name);self.current.setToolTip(str(target))
            self.status.setText('Model imported and verified.');self.remember()
        except Exception as exc:QMessageBox.warning(self,'Model could not be imported',str(exc))
    def pick(self):
        if self.process:return
        f,_=QFileDialog.getOpenFileName(self,'Select a reference',str(self.source.parent if self.source else Path.home()/'Pictures'),'Images (*.png *.jpg *.jpeg *.webp)')
        if f:self.load(f)
    def load(self,f):
        if self.process:return
        try:
            f=Path(f);im=read_image(f)
        except Exception as exc:
            QMessageBox.warning(self,'Cannot open image',str(exc));return
        self.source=f;self.left.load(im);self.slider.setValue(100);self.left.setCursor(Qt.CursorShape.OpenHandCursor)
        self.ltag.setText(f'{im.width} × {im.height}');self.lnote.setText('Drag to crop   ·   Double-click to mark eyes');self.lnote.setToolTip(str(f))
        self.clear_card();self.reframed();self.update_input()
    def reset_crop(self):
        self.left.ax=self.left.ay=.5;self.left.mark=None;self.slider.setValue(100)
        self.left.refresh();self.reframed()
    def set_zoom(self,n):
        self.zoomTitle.setText(f'Zoom   {n}%');self.left.zoom=n/100;self.left.mark=None;self.left.refresh()
        self.reframed()
    def reframed(self):
        self.openReview.setEnabled(False);self.checkStages.setEnabled(False);self.update_input()
        if self.result:
            self.result=None;self.openLast.setEnabled(False)
        if not self.initial:self.right.load(None);self.rtag.setText('0 layers')
        self.rnote.setText('Ready for a new card' if not self.initial else 'Starting from an existing card')
        self.progress.setValue(0)
        self.status.setText('Ready to generate.' if self.mode.currentData()!='manual' else 'Double-click between the eyes on the reference.')
        self.summary.setText('Local export   ·   card.json, layers.csv and PNG previews');self.update_input()
    def import_card(self):
        f,_=QFileDialog.getOpenFileName(self,'Refine or resume a native card',str(self.folder),'E7 card or checkpoint (*.json)')
        if not f:return
        try:
            c=card.read(f);n=card.validate(c)
            if c.get('texts'):raise ValueError('This version refines shape-only cards.')
            from common import native
            im=native(c['layers'])
        except Exception as exc:QMessageBox.warning(self,'Card cannot be refined',str(exc)[:400]);return
        self.initial=f;self.limit.setMinimum(n);self.limit.setValue(130);self.clear.show();self.reframed()
        self.right.load(im);self.rtag.setText(f'{n} layers');self.status.setText('Refinement will save a separate copy.')
    def clear_card(self):
        self.initial=None;self.limit.setMinimum(1);self.clear.hide();self.reframed()
    def open_folder(self):
        try:self.folder.mkdir(parents=True,exist_ok=True)
        except OSError as e:QMessageBox.warning(self,'Cannot open folder',str(e));return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))
    def review_card(self):
        if self.result:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result/'review.png')))
    def open_last(self):
        if self.result:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result)))
    def view_card(self):
        if not self.result:return
        dlg=QDialog(self);dlg.setWindowTitle('Native preview  ·  840 × 1240')
        panel=box(dlg,6);area=QScrollArea();img=QLabel();img.setPixmap(QPixmap(str(self.result/'preview.png')));area.setWidget(img);panel.addWidget(area)
        dlg.resize(880,820);dlg.exec()
    def toggle(self,on):
        for w in self.controls:w.setEnabled(not on)
        self.left.busy=on
        self.generate.setObjectName('stop' if on else 'primary')
        self.generate.setText('Cancel' if on else 'Generate card')
        self.generate.style().unpolish(self.generate);self.generate.style().polish(self.generate)
        if not on:self.update_input()
    def action(self,*,frame=False):
        if self.process:
            self.cancelled=True;self.process.kill();return
        if not self.source:return
        self.temp=tempfile.TemporaryDirectory(prefix='e7portrait-')
        self.job=Path(self.temp.name)/'job.json';self.position=0;self.issue='';self.warning='';self.cancelled=False
        self.pending=None;self.framing=frame;self.proposal=None
        self.checkStages.setEnabled(False)
        spec=dict(direction=self.direction.text(),reframe=frame,input=str(self.source),destination=str(self.folder),crop=[self.left.zoom,self.left.ax,self.left.ay],
             quality=self.quality.currentData(),limit=self.limit.value(),mode=self.mode.currentData(),
             point=self.left.mark,initial=self.initial,model=str(self.model),
             portrait_options=self.options,seed=self.seed)
        self.job.write_text(json.dumps(spec),encoding='utf-8')
        self.result=None;self.openLast.setEnabled(False);self.openReview.setEnabled(False)
        self.right.load(None);self.rtag.setText('0 layers');self.rnote.setText('Starting local worker…')
        self.status.setText('Framing the face…' if frame else 'Reading model…');self.progress.setValue(2)
        self.summary.setText('The reference stays on this computer.')
        self.process=QProcess(self)
        self.process.setProgram(sys.executable)
        args=[] if getattr(sys,'frozen',False) else ['-B','-X','utf8',str(APP/'launch.py')]
        self.process.setArguments(args+['--run',str(self.job)])
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.toggle(True);self.process.start();self.timer.start()
    def process_error(self,error):
        if error==QProcess.ProcessError.FailedToStart:
            self.issue='The rendering worker could not start.';self.finished(1)
    def receive(self):
        if not self.process:return
        try:
            with self.job.with_suffix('.events').open('rb') as f:
                f.seek(self.position);lines=f.readlines()
        except OSError:return
        for raw in lines:
            if not raw.endswith(b'\n'):break
            self.position+=len(raw)
            try:data=json.loads(raw)
            except ValueError:continue
            if 'framing' in data:self.proposal=data['framing']
            if data.get('budget') and not self.warning:
                stages=data['budget']
                foundation=sum(s['layers'] for s in stages if s['region'] in ('silhouette','skin') or s['name'].startswith('Main hair'))
                features=sum(s['layers'] for s in stages if s['region'] in ('left','right','nose','mouth','brow1','brow2'))
                remaining=self.limit.value()-foundation-features
                self.summary.setText('Sketch   →   Full silhouette   →   Expression   →   Contour cleanup')
            if 'working' in data:self.pending=Path(data['working'])
            if 'message' in data:self.status.setText(data['message'])
            if 'fraction' in data:self.progress.setValue(int(data['fraction']*1000))
            if data.get('sketch'):self.rtag.setText('Sketch')
            if 'preview' in data:
                try:self.right.load(read_image(data['preview']))
                except (OSError,ValueError):pass
            if 'mode' in data:self.rnote.setText({'auto':'Qwen4 + native shapes','detail':'Shape model only','manual':'Manual eye priority'}.get(data['mode'],'Native shapes'))
            if 'count' in data:self.rtag.setText(str(data['count'])+' layers')
            if 'warning' in data:self.warning=data['warning'];self.summary.setText(self.warning);self.summary.setToolTip(self.warning)
            if 'error' in data:self.issue=data['error']
            if 'done' in data:
                self.result=Path(data['done']);self.right.load(read_image(self.result/'preview.png'))
                smaller=data['report'].get('compact_layers')
                self.rnote.setText(f'Verified   ·   {smaller}-layer option in compact' if smaller else 'Verified   ·   Click to inspect at full size')
                self.checkStages.setEnabled((self.result/'stages.png').is_file())
                self.openReview.setEnabled((self.result/'review.png').is_file())
                self.openLast.setEnabled(True);self.summary.setText(self.warning or f"Saved in {data['report']['elapsed_s']:.1f} s   ·   {self.result.name}");self.summary.setToolTip(self.warning or str(self.result))
    def finished(self,code,*extra):
        if self.process is None:return
        self.timer.stop();self.receive()
        proc=self.process;self.process=None;self.toggle(False)
        if self.framing:
            self.progress.setValue(0)
            if self.proposal and not self.cancelled:
                zoom,px,py=self.proposal
                self.slider.setValue(round(100*zoom))
                self.left.ax=px;self.left.ay=py;self.left.mark=None
                self.left.refresh();self.reframed()
                self.summary.setText('Face framed   ·   Drag to adjust or use Reset')
            else:
                self.status.setText('Framing stopped.' if self.cancelled else 'Adjust the crop manually.')
                self.rnote.setText('Ready for a new card')
                self.summary.setText(self.issue or 'Crop unchanged.')
        elif self.cancelled or not self.result:
            self.progress.setValue(0)
            self.status.setText('Generation stopped.' if self.cancelled else 'Generation failed.')
            self.rnote.setText('Incomplete card')
            chk=self.pending and (self.pending/'checkpoint.json').is_file()
            if chk:self.summary.setText('Resume with Refine card and the saved checkpoint.json.')
            if not self.cancelled:
                reason=self.issue or 'The worker stopped. Try Shape model only, or close other large applications.'
                self.summary.setText(reason);self.summary.setToolTip(reason)
                if self.pending is not None and self.job.with_suffix('.log').exists():
                    try:shutil.copyfile(self.job.with_suffix('.log'),self.pending/'error.log')
                    except OSError:pass
        proc.deleteLater()
        try:self.temp.cleanup()
        except OSError:pass
    def closeEvent(self,event):
        if self.process:
            self.cancelled=True;self.process.kill();self.process.waitForFinished(4000)
        event.accept()
