"""Local diagnostic cases only. A command in the log is not a successful action."""
from collections import Counter
import json


def cases(session, live):
    for path in sorted(session.glob('[0-9]*.json')):
        game = json.loads(path.read_text())
        if str(game.get('start')) != path.stem or not game.get('placement'):
            continue
        rounds = game['rounds']
        for i, row in enumerate(rounds):
            stage = row['stage']
            plans = row.get('plans', [])
            drags = Counter(a for a in row.get('actions', []) if a.startswith('Thử lắp '))
            repeats = {a: n for a,n in drags.items() if n > 1}
            pressure = [j for j,(hp,gold,_,goal,_) in enumerate(plans)
                        if 0 < hp <= 35 and gold >= 2 and goal in ('roll','level')]
            if not (repeats or pressure):
                continue
            review = live / f'{path.stem}-{stage}.json'
            findings = None
            if review.exists():
                findings = [f for f in json.loads(review.read_text()).get('findings', [])
                            if f.get('stage') == stage]
            nxt = rounds[i+1] if i+1 < len(rounds) else {}
            yield dict(game=game['start'], stage=stage, assisted=game.get('assisted'),
                       placement=game['placement'], review_only=True, repeated_attempts=repeats,
                       pressure_indices=pressure, plans=plans, details=row.get('details'),
                       actions=row.get('actions'), last_field=row.get('field'),
                       opponents=row.get('opponents'), findings=findings,
                       next_observed={k:nxt.get(k) for k in ('stage','hp0','gold0')} if nxt else None)
