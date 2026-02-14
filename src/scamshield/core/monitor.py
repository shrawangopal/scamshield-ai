from scamshield.core.modeling import model_info

def stats_summary():
    return {'model': model_info(), 'note': 'Call POST /model/train to improve performance.'}
