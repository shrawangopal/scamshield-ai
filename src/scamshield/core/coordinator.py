from scamshield.core.agents import RiskAgent, EvidenceAgent, ReplyAgent

class Coordinator:
    def __init__(self):
        self.risk = RiskAgent()
        self.evidence = EvidenceAgent()
        self.reply = ReplyAgent()

    def analyze(self, text: str, mode: str = 'listing'):
        r = self.risk.run(text)
        e = self.evidence.run(text)
        rp = self.reply.run(r.data['risk_label'])
        explanation = f"Risk is {r.data['risk_label']} because the model + rules detected patterns often used in scams. If anything feels off, force a public meetup and refuse deposits/codes."
        return {
            'ok': True,
            'mode': mode,
            'risk_score': float(r.data['risk_score']),
            'risk_label': r.data['risk_label'],
            'red_flags': e.data['red_flags'],
            'safe_reply': rp.data['safe_reply'],
            'next_steps': rp.data['next_steps'],
            'explanation': explanation,
        }
