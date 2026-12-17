"""Body-part map: where the hair, face, eyes, mouth, skin, clothing, accessories and effects are.

A ConvNeXt-Base (SmilingWolf wd-convnext-tagger-v3, Apache-2.0) + FPN network trained for this app on
anime frames labelled by part (D:\\EpicSevenAI\\engine\\training\\parts). It runs on the CPU with ONNX
Runtime, about 0.8 s per pass; the map is the average of the image and its mirror. Only the weights
ship; the training frames never do.

Used by character.analyse: ToonOut's character mask misses parts it should keep (a black sleeve, a
cheek against a pale sky), and colour rules flag fire-lit skin as effects. The part map adds what it
calls character to the mask and keeps effects off pixels it calls a body part."""
from pathlib import Path
import os
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
MODEL = os.environ.get('E7_PARTS_MODEL', 'parts-r2.onnx')
CLASSES = ('background', 'hair', 'face', 'eyes', 'mouth', 'skin', 'clothing', 'accessory', 'effects')
SIZE = (384, 576)  # W, H fed to the network (the card's 378 x 558, resized)
_session = None


def model_path():
    for p in (ROOT / 'models' / MODEL, Path(sys.executable).parent / 'models' / MODEL):
        if p.is_file():
            return p
    return None


def available():
    return os.environ.get('E7_PARTS', '1') != '0' and model_path() is not None


def _session_run(x):
    global _session
    if _session is None:
        if (ROOT / 'landmark-deps').is_dir():
            sys.path.insert(0, str(ROOT / 'landmark-deps'))
        import onnxruntime as rt
        opt = rt.SessionOptions(); opt.intra_op_num_threads = 4; opt.inter_op_num_threads = 1
        _session = rt.InferenceSession(str(model_path()), sess_options=opt, providers=['CPUExecutionProvider'])
    return _session.run(None, {_session.get_inputs()[0].name: x})[0]


def probabilities(im, size=None):
    """Part probabilities (9, H, W) at size (W, H), default the size of im. None when the model is missing."""
    if not available():
        return None
    size = size or im.size
    x = np.asarray(im.convert('RGB').resize(SIZE, Image.Resampling.BILINEAR), np.float32) / 127.5 - 1
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    logits = _session_run(x)[0] + _session_run(np.ascontiguousarray(x[..., ::-1]))[0][..., ::-1]
    logits = logits - logits.max(0, keepdims=True)
    p = np.exp(logits); p /= p.sum(0, keepdims=True)
    return np.stack([np.asarray(Image.fromarray(np.float32(c)).resize(size, Image.Resampling.BILINEAR), np.float32) for c in p])


def labels(p):
    return p.argmax(0)


def character(p):
    """Probability that a pixel belongs to the character (any part but background and effects)."""
    return np.clip(1 - p[CLASSES.index('background')] - p[CLASSES.index('effects')], 0, 1)
