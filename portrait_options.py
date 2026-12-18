"""Per-job portrait options shared by the desktop and the isolated worker."""
import os

OPTIONS = (
    ('scene', 'Match the scene colour',
     'The background is always one colour from the scene. This also looks for sky between strands of hair and below the jaw.'),
    ('forms', 'Compare face and hair shapes',
     'Try an extra layout using larger shapes for the jaw, hair and clothing. Keep the existing layouts in the comparison. Requires 63 layers and takes longer.'),
    ('iris', 'Check eye colour',
     'Compare the original with two palette adjustments. Preserve the eye shape and protect nearby skin and hair.'),
)


def normalize(settings):
    """Use only the supported keys, even when loading a preference file from another version."""
    if not isinstance(settings,dict):
        settings={}
    return {key:settings.get(key) is True for key,_,_ in OPTIONS}


def seed_value(value):
    return value if type(value) is int and 0 <= value <= 2147483647 else 42


def configure(job):
    # CLI benchmarks without a portrait_options entry control the switches themselves.
    if 'portrait_options' not in job:
        return
    opts=normalize(job['portrait_options'])
    if job.get('initial') or int(job.get('limit',130))<35:
        opts=normalize({})
    for key,flag in [('scene','E7_SCENE'),('forms','E7_BIGFORMS'),('iris','E7_IRIS')]:
        os.environ[flag]='1' if opts[key] else '0'
    os.environ['E7_BG']='2'   # v12: the one-colour scene background is the default; 'scene' adds the extras below
    os.environ['E7_SCENE_REVIEW']='1' if opts['scene'] else '0'
