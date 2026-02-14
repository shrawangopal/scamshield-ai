from scamshield.core.coordinator import Coordinator

def test_analyze():
    c = Coordinator()
    out = c.analyze('Need deposit via Zelle to hold. WhatsApp me.', mode='listing')
    assert out['risk_label'] in ['LOW','MEDIUM','HIGH']
    assert isinstance(out['red_flags'], list)
