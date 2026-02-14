import re

def tokenize(s: str):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s$]", " ", s)
    return [t for t in s.split() if t]
