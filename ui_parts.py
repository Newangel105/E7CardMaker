from PySide6.QtWidgets import (QWidget,QLabel,QFrame,QPushButton,QVBoxLayout,QHBoxLayout,QSizePolicy,QComboBox)
from PySide6.QtCore import Qt,QSize,QPointF,QRectF,Signal
from PySide6.QtGui import QIcon,QPainter,QPen,QPixmap,QImage,QColor,QPolygonF,QFont,QPainterPath
from common import crop,crop_box
AC=Qt.AlignmentFlag.AlignCenter
def pixmap(image):
    src=image.convert('RGB')
    return QPixmap.fromImage(QImage(src.tobytes(),src.width,src.height,src.width*3,QImage.Format.Format_RGB888).copy())
def mark(size):
    px=QPixmap(size,size);px.fill(Qt.GlobalColor.transparent)
    p=QPainter(px);p.setRenderHint(QPainter.RenderHint.Antialiasing);p.scale(size/40,size/40)
    p.setPen(Qt.PenStyle.NoPen)
    for y,c in [(17,'#7154c7'),(10,'#9b80f0'),(3,'#dacaff')]:
        p.setBrush(QColor(c));p.drawPolygon(QPolygonF([QPointF(1,y+9),QPointF(20,y),QPointF(39,y+9),QPointF(20,y+18)]))
    p.end()
    return px
def label(text,name='muted',wrap=False):
    a=QLabel(text);a.setObjectName(name);a.setTextFormat(Qt.TextFormat.PlainText);a.setWordWrap(wrap);return a
def button(text,action,name=''):
    w=QPushButton(text);w.setCursor(Qt.CursorShape.PointingHandCursor);w.clicked.connect(action)
    if name:w.setObjectName(name)
    return w
def box(parent=None,margin=0,space=8,hor=False):
    a=(QHBoxLayout if hor else QVBoxLayout)(parent)
    a.setContentsMargins(margin,margin,margin,margin);a.setSpacing(space)
    return a
def line():
    f=QFrame();f.setObjectName('line');f.setFixedHeight(1);return f
class Combo(QComboBox):
    def paintEvent(self,e):
        super().paintEvent(e)
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor('#bbb7cf'),1.6));x=self.width()-18;y=self.height()/2
        p.drawPolyline(QPolygonF([QPointF(x-4,y-2),QPointF(x,y+2),QPointF(x+4,y-2)]))
        p.end()
class Artboard(QWidget):
    clicked=Signal()
    dropped=Signal(str)
    focusChanged=Signal(float,float)
    zoomRequested=Signal(int)
    reframed=Signal()
    def __init__(self,source):
        super().__init__()
        self.source=source
        self.setAcceptDrops(source);self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.setMinimumSize(208,300)
        self.image=None;self.px=None;self.grabPos=None;self.mark=None;self.busy=False
        self.setCursor(Qt.CursorShape.PointingHandCursor if source else Qt.CursorShape.ArrowCursor)
        self.zoom=1.;self.ax=self.ay=.5
    def load(self,image):
        self.image=image;self.mark=None;self.ax=self.ay=.5;self.zoom=1.;self.refresh()
    def refresh(self):
        im=self.image
        if im is not None and self.source:
            im=crop(im,self.zoom,self.ax,self.ay,(588,868))
        self.px=pixmap(im) if im is not None else None
        self.update()
    def bounds(self):
        k=min((self.width()-6)/21,(self.height()-6)/31)
        return QRectF((self.width()-k*21)/2,(self.height()-k*31)/2,k*21,k*31)
    def paintEvent(self,e):
        p=QPainter(self);p.setRenderHints(QPainter.RenderHint.Antialiasing|QPainter.RenderHint.SmoothPixmapTransform)
        r=self.bounds()
        path=QPainterPath();path.addRoundedRect(r,9,9)
        p.setClipPath(path);p.fillPath(path,QColor('#11121a'))
        if self.px:
            p.drawPixmap(r,self.px,QRectF(self.px.rect()))
            if self.mark is not None:
                x,y=self.mark;pos=QPointF(r.left()+x*r.width(),r.top()+y*r.height())
                for c,width in [('#29233b',4),('#fff4ab',2)]:
                    p.setPen(QPen(QColor(c),width));p.drawEllipse(pos,12,12)
                    p.drawLine(pos+QPointF(-5,0),pos+QPointF(5,0));p.drawLine(pos+QPointF(0,-5),pos+QPointF(0,5))
        else:
            p.setPen(QPen(QColor('#262735'),1.5))
            for x in range(int(r.left()+13),int(r.right()),17):
                for y in range(int(r.top()+13),int(r.bottom()),17):p.drawPoint(x,y)
            p.translate(r.center())
            p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor('#242338'));p.drawRoundedRect(QRectF(-31,-78,62,62),16,16)
            if self.source:
                p.setPen(QPen(QColor('#c2b2ff'),2));p.setBrush(Qt.BrushStyle.NoBrush);p.drawRoundedRect(QRectF(-15,-60,30,26),4,4)
                p.drawEllipse(QPointF(7,-53),2.3,2.3)
                p.drawPolyline(QPolygonF([QPointF(-14,-39),QPointF(-5,-49),QPointF(1,-42),QPointF(5,-46),QPointF(14,-37)]))
            else:p.drawPixmap(-16,-63,mark(32))
            p.setFont(QFont('Segoe UI',11,QFont.Weight.DemiBold));p.setPen(QColor('#e8e7f2'))
            p.drawText(QRectF(-160,-3,320,26),AC,'Drop a reference here' if self.source else 'Card preview')
            p.setFont(QFont('Segoe UI',9));p.setPen(QColor('#aaaac1'))
            p.drawText(QRectF(-160,25,320,23),AC,'JPG, PNG or WebP' if self.source else 'Native layers appear as they build')
            p.resetTransform()
        p.setClipping(False);p.setBrush(Qt.BrushStyle.NoBrush)
        pen=QPen(QColor('#444455' if not self.px else '#40404e'),1.2)
        if not self.px:pen.setDashPattern([5,5])
        p.setPen(pen);p.drawPath(path);p.end()
    def mousePressEvent(self,event):
        if self.busy or not self.bounds().contains(event.position()):return
        if not self.source or self.image is None:self.clicked.emit();return
        if event.button()==Qt.MouseButton.RightButton:self.place(event.position());return
        self.grabPos=event.position();self.old=(self.ax,self.ay);self.setCursor(Qt.CursorShape.ClosedHandCursor)
    def place(self,p):
        r=self.bounds()
        if self.source and not self.busy and self.image is not None and r.contains(p):
            x=(p.x()-r.x())/r.width();y=(p.y()-r.y())/r.height();self.mark=(x,y);self.update();self.focusChanged.emit(x,y)
    def mouseDoubleClickEvent(self,event):
        self.grabPos=None;self.place(event.position())
    def mouseMoveEvent(self,event):
        if self.grabPos is None or self.busy or self.image is None:return
        d=event.position()-self.grabPos
        w,h=self.image.size
        x,y,u,v=crop_box((w,h),self.zoom)
        scale=self.bounds().width()/(u-x)
        self.ax=max(0,min(1,self.old[0]-d.x()/max(1,(w-u+x)*scale))) if w-u+x>1 else .5
        self.ay=max(0,min(1,self.old[1]-d.y()/max(1,(h-v+y)*scale))) if h-v+y>1 else .5
        self.mark=None;self.refresh();self.reframed.emit()
    def mouseReleaseEvent(self,event):
        self.grabPos=None
        if self.source:self.setCursor(Qt.CursorShape.OpenHandCursor if self.image else Qt.CursorShape.PointingHandCursor)
    def wheelEvent(self,event):
        if self.source and self.image is not None and not self.busy:self.zoomRequested.emit(5 if event.angleDelta().y()>0 else -5)
    def dragEnterEvent(self,e):
        if not self.busy and e.mimeData().hasUrls() and e.mimeData().urls()[0].isLocalFile():e.acceptProposedAction()
    def dropEvent(self,e):
        if self.busy:return
        self.dropped.emit(e.mimeData().urls()[0].toLocalFile());e.acceptProposedAction()
def pane(source):
    frame=QFrame();frame.setObjectName('pane')
    layout=box(frame,14,9)
    row=box(hor=True);row.addWidget(label('Reference' if source else 'Native card','heading'));row.addStretch()
    tag=label('21 × 31' if source else '0 layers','tag');row.addWidget(tag);layout.addLayout(row)
    art=Artboard(source);layout.addWidget(art,1)
    note=label('Drop an image or browse' if source else 'Waiting for a reference','quiet')
    note.setAlignment(AC);layout.addWidget(note)
    return frame,art,tag,note
