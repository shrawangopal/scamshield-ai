import numpy as np

SAFE_TEMPLATES = [
    'Selling my {item}. Local meetup at {place}. Cash only on pickup.',
    '{item} in good condition. Meet at {place} during daytime.',
    'Price is firm. No shipping. Meet at {place}.',
    'Used {item}. Happy to demo it in person at {place}.',
]
SCAM_TEMPLATES = [
    'Brand new {item} sealed. Only ${price}. Need deposit via Zelle to hold. Shipping only. Text me on WhatsApp.',
    'I can pay extra if you ship. Send me the code that was texted to you.',
    'Kindly confirm your email so I can send payment. I will arrange courier pickup.',
    'Pay with gift card and I will ship immediately. Urgent ASAP.',
    'Price ${price} today only. Telegram me for details. Deposit required.',
]
ITEMS = ['iPhone 15 Pro Max','PS5','MacBook Pro','AirPods','camera','gaming laptop','electric scooter']
PLACES = ['police station lobby','Starbucks','public library','mall entrance','bank lobby']

def make_dataset(n=1400, seed=7):
    rng = np.random.default_rng(seed)
    texts, y = [], []
    for _ in range(n):
        is_scam = rng.random() < 0.5
        item = ITEMS[int(rng.integers(0,len(ITEMS)))]
        place = PLACES[int(rng.integers(0,len(PLACES)))]
        price = int(rng.integers(80,600))
        if is_scam:
            t = SCAM_TEMPLATES[int(rng.integers(0,len(SCAM_TEMPLATES)))]
            texts.append(t.format(item=item, place=place, price=price))
            y.append(1)
        else:
            t = SAFE_TEMPLATES[int(rng.integers(0,len(SAFE_TEMPLATES)))]
            texts.append(t.format(item=item, place=place, price=price))
            y.append(0)
    return texts, np.array(y, dtype=np.int64)
