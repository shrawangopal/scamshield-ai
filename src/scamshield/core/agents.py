from dataclasses import dataclass
from scamshield.core.modeling import predict_risk
from scamshield.core.rules import extract_red_flags

@dataclass
class AgentOut:
    ok: bool
    data: dict
    notes: str = ''

class RiskAgent:
    def run(self, text: str) -> AgentOut:
        # Base model score
        p, _ = predict_risk(text)

        # Rule flags
        flags = extract_red_flags(text)
        n = len(flags)

        t = text.lower()

        # HARD scam signals (these justify HIGH)
        hard = 0
        if ("code" in t and ("text" in t or "sms" in t or "verification" in t)):
            hard += 1
        if "gift card" in t or ("gift" in t and "card" in t):
            hard += 1
        if ("deposit" in t or "hold" in t) and ("zelle" in t or "cashapp" in t or "venmo" in t):
            hard += 1
        if "whatsapp" in t or "telegram" in t:
            hard += 1
        if "shipping only" in t:
            hard += 1
        if "courier" in t or ("arrange" in t and "pickup" in t):
            hard += 1

        # SOFT suspicion signals (should usually cap at MEDIUM)
        soft = 0
        if "venmo" in t or "cashapp" in t or "zelle" in t:
            soft += 1
        if "ship" in t or "shipping" in t:
            soft += 1
        if "pay extra" in t or "overpay" in t:
            soft += 1

        # SAFE signals (reduce risk when user is willing to meet)
        safe = 0
        safe_signals = ["meet", "meetup", "in person", "public", "police", "station", "bank", "cash on pickup", "cash only", "local pickup", "demo", "inspect"]
        for s in safe_signals:
            if s in t:
                safe += 1

        # Start from model score but do NOT let it dominate when there are no hard flags
        score = p

        # Gentle bump from rules (small!)
        score += 0.03 * n

        # If they show willingness to meet, pull it down
        if hard == 0 and safe >= 1:
            score -= 0.12
        if hard == 0 and safe >= 2:
            score -= 0.08

        # If there are no hard flags, cap risk so it doesn't randomly hit HIGH
        if hard == 0:
            # soft-only messages should not be HIGH
            score = min(score, 0.69 if soft >= 2 else 0.74)

        # Hard-flag escalation
        if hard >= 3:
            score = max(score, 0.92)
        elif hard == 2:
            score = max(score, 0.80)
        elif hard == 1:
            score = max(score, 0.55)

        # Clamp
        score = max(0.0, min(1.0, score))

        risk_label = "HIGH" if score >= 0.75 else ("MEDIUM" if score >= 0.5 else "LOW")
        return AgentOut(True, {"risk_score": float(score), "risk_label": risk_label}, "Calibrated model + rules risk score.")

class EvidenceAgent:
    def run(self, text: str) -> AgentOut:
        flags = extract_red_flags(text)
        if not flags:
            flags = ['• No obvious scam keywords detected, but still use safe meetup practices.']
        return AgentOut(True, {'red_flags': flags}, 'Extracted red flags')

class ReplyAgent:
    def run(self, risk_label: str) -> AgentOut:
        if risk_label == 'HIGH':
            reply = 'I only do in-person meetup at a public place (police station/bank). Cash on pickup only. No deposits, no shipping, no codes.'
            steps = ['1) Refuse deposits and instant payments for strangers.', '2) Meet in public during daylight.', '3) Never share verification codes.', '4) If they push off-platform, stop responding.']
        elif risk_label == 'MEDIUM':
            reply = 'In-person public meetup only. Cash on pickup (or platform escrow if available).'
            steps = ['1) Confirm meetup', '2) Inspect item', '3) Keep convo on-platform']
        else:
            reply = 'Sounds good. Let\'s meet in public, inspect/demo, then pay.'
            steps = ['1) Meet in public', '2) Inspect/demo', '3) Pay after verification']
        return AgentOut(True, {'safe_reply': reply, 'next_steps': steps}, 'Generated reply')
