import re

RED_FLAG_PATTERNS = [
    (r"\bzelle\b", "Asks for Zelle (common scam payment)."),
    (r"\bcashapp\b|\bvenmo\b", "Pushes instant payment apps."),
    (r"\bgift\s*card\b", "Gift card payment request."),
    (r"\bdeposit\b|\bhold\b", "Asks for deposit to hold item."),
    (r"\bshipping\s*only\b|\bship\b", "Avoids local meetup; shipping-only scams are common."),
    (r"\bwhatsapp\b|\btelegram\b", "Moves convo off-platform (WhatsApp/Telegram)."),
    (r"\bcode\b.*\btext(ed)?\b", "Requests verification code (account takeover scam)."),
    (r"\bkindly\b", "Unnatural phrasing often seen in scams."),
    (r"\burgent\b|\basap\b|\bimmediately\b", "High-pressure language."),
    (r"\bI can pay extra\b", "Overpay + ship pattern."),
]

def extract_red_flags(text: str):
    t = text.lower()
    flags = []
    for pat, msg in RED_FLAG_PATTERNS:
        if re.search(pat, t):
            flags.append('• ' + msg)
    return flags
