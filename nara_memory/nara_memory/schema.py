"""Saída estruturada do LLM (o artigo-base relata JSON inválido como causa de falha; aqui ela é validada).

{"target": "red box", "room": "kitchen" | null, "time": {"kind": "now|yesterday|days_ago|usual", "k": 2}}
"""
import json

KINDS = {'now', 'yesterday', 'days_ago', 'usual'}


def parse(text, rooms):
    """Devolve (dict, None) se válido, ou (None, motivo). Aceita o JSON cercado por texto."""
    try:
        a, b = text.index('{'), text.rindex('}') + 1
        d = json.loads(text[a:b])
    except (ValueError, json.JSONDecodeError):
        return None, 'json'
    if not isinstance(d.get('target'), str) or not d['target'].strip():
        return None, 'target'
    room = d.get('room')
    if room is not None and room not in rooms:
        return None, 'room'
    t = d.get('time') or {'kind': 'now'}
    if t.get('kind') not in KINDS:
        return None, 'time'
    if t['kind'] == 'days_ago' and not (isinstance(t.get('k'), int) and t['k'] >= 1):
        return None, 'k'
    return dict(target=d['target'].strip().lower(), room=room, time=t), None


import re

HABIT = re.compile(r'\b(usually|normally|typically|habitually)\b', re.I)
AGO = re.compile(r'\b(\d+|one|two|three|four|five|six)\s+days?\s+ago\b', re.I)
NUM = dict(one=1, two=2, three=3, four=4, five=5, six=6)


def guard(text, raw, rooms):
    """Verificação determinística da interpretação do LLM contra o texto do pedido (ajuste do piloto W1).

    O Qwen3-4B preencheu o cômodo em pedidos que não citam cômodo e marcou "usual" em pedidos no presente,
    apesar do prompt. Regras: o cômodo só vale se o seu nome aparecer no texto (nome inválido vira None, sem
    descartar a interpretação); "yesterday" e "N days ago" no texto prevalecem; "usual" só vale com palavra de
    hábito e sem "back" ("is it back in its usual place" pede o lugar de hoje). Devolve (dict, None, mudanças) ou
    (None, motivo, [])."""
    try:
        a, b = raw.index('{'), raw.rindex('}') + 1
        d = json.loads(raw[a:b])
    except (ValueError, json.JSONDecodeError):
        return None, 'json', []
    if not isinstance(d.get('target'), str) or not d['target'].strip():
        return None, 'target', []
    low = text.lower(); ch = []
    room = d.get('room')
    named = [r for r in rooms if r.lower() in low]
    new_room = (room if room in named else (named[0] if len(named) == 1 else None))
    if new_room != room:
        ch.append(f'room:{room}->{new_room}')
    t = d.get('time') if isinstance(d.get('time'), dict) else {}
    kind = t.get('kind') if t.get('kind') in KINDS else 'now'
    m = AGO.search(low)
    if 'yesterday' in low:
        nt = {'kind': 'yesterday'}
    elif m:
        k = m.group(1).lower(); nt = {'kind': 'days_ago', 'k': int(k) if k.isdigit() else NUM[k]}
    elif HABIT.search(low) and not re.search(r'\bback\b', low):
        nt = {'kind': 'usual'}
    elif kind in ('usual', 'yesterday', 'days_ago'):
        nt = {'kind': 'now'}          # tempo passado ou hábito sem nenhuma marca no texto
    else:
        nt = {'kind': kind}
    if nt != {k: v for k, v in t.items() if k in ('kind', 'k')}:
        ch.append(f"time:{t.get('kind')}->{nt['kind']}")
    return dict(target=d['target'].strip().lower(), room=new_room, time=nt), None, ch


LOC = r'\b(?:in|at|inside|from|near|on|to)\s+the\s+{room}(?=\s*(?:$|[,.;:!?]|(?:and|now|please|where|so|then)\b))'
SELF = r"\b(?:i'm|i am|we're|we are)\s+(?:now\s+)?(?:in|at)\s+the\s+{room}\b"


def guard2(text, raw, rooms):
    """guard() com o cômodo lido como LOCAL DO OBJETO: conta só "in/at/from/near/to the <cômodo>", não conta o cômodo
    onde o usuário diz estar ("I'm in the kitchen") nem o cômodo dentro do nome do objeto ("kitchen utensils")."""
    d, err, ch = guard(text, raw, rooms)
    if d is None:
        return d, err, ch
    low = text.lower()
    # tempo: "the day before yesterday" = 2 dias; hábito aceita usual/normal/typical/habit/always/generally (sem "back");
    # sem marca no texto, vale o que o LLM disse, exceto passado ou hábito sem marca nenhuma (vira "now")
    try:
        llm_t = json.loads(raw[raw.index('{'):raw.rindex('}') + 1]).get('time') or {}
    except (ValueError, json.JSONDecodeError, AttributeError):
        llm_t = {}
    m = AGO.search(low)
    if 'day before yesterday' in low:
        nt = {'kind': 'days_ago', 'k': 2}
    elif 'yesterday' in low:
        nt = {'kind': 'yesterday'}
    elif m:
        k = m.group(1).lower(); nt = {'kind': 'days_ago', 'k': int(k) if k.isdigit() else NUM[k]}
    elif re.search(r'\b(usual|usually|normal|normally|typical|typically|habitual|habitually|always|generally)\b', low) \
            and not re.search(r'\bback\b', low):
        nt = {'kind': 'usual'}
    else:
        nt = {'kind': 'now'}
    if nt != d['time']:
        ch = ch + [f"time2:{d['time'].get('kind')}->{nt['kind']}"]; d = dict(d, time=nt)
    _ = llm_t
    named = [r for r in rooms if re.search(LOC.format(room=re.escape(r.lower())), low)
             and not re.search(SELF.format(room=re.escape(r.lower())), low)]
    new = named[0] if len(named) == 1 else None
    if new != d['room']:
        ch = ch + [f"room2:{d['room']}->{new}"]; d = dict(d, room=new)
    return d, None, ch


def repair(raw):
    """Repara desvios de esquema vistos nos testes de interpretação: "time": "now" (texto) e "value" no lugar de "k"."""
    try:
        d = json.loads(raw[raw.index('{'):raw.rindex('}') + 1])
    except (ValueError, json.JSONDecodeError):
        return raw
    t = d.get('time')
    if isinstance(t, str):
        d['time'] = {'kind': t.strip().lower()}
    elif isinstance(t, dict) and 'k' not in t and 'value' in t:
        t['k'] = t.pop('value')
    return json.dumps(d)
