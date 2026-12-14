"""Instruções para os testes de interpretação (P0 a P6), com gabarito de alvo, cômodo e tempo.

Três conjuntos:
- dev (100): escolhe a melhor variante de prompt;
- test (200): confirma, com modelos de frase que o dev não usa;
- piloto (60): as instruções do piloto W1, para ligar com os resultados anteriores.
Nenhum modelo de frase de dev/test repete o piloto. Gabarito do cômodo: o cômodo onde o pedido diz que o OBJETO está
(None se o pedido não diz; o cômodo onde o usuário está não conta). Uso: gen_interp.py <objects_w1.yaml> <instructions_day3.jsonl> <saida>
"""
import json, random, sys, hashlib, yaml

OBJ, PILOT, OUT = sys.argv[1:4]
O = yaml.safe_load(open(OBJ)); NAMES = list(O)
ROOMS = ['bedroom', 'family room', 'living room', 'gym', 'kitchen']
WORDS = {2: 'two', 3: 'three', 4: 'four', 5: 'five'}

# frases indiretas novas, separadas por conjunto (as do piloto ficam de fora)
IND = {
    'exercise ball': (["My physiotherapist told me to do ball exercises", "I want to bounce on something to train my balance"],
                      ["Time for my core workout on the big inflatable ball", "I'd like to do my rehab stretches with the ball"]),
    'trash can': (["I have an empty yogurt cup to get rid of", "Where can I dump these wrappers?"],
                  ["This banana peel has to go in the rubbish", "I need to discard this old receipt"]),
    'office chair': (["My friend needs a seat while she visits", "Someone has to sit down to help me with my shoes"],
                     ["Find a place where my nurse can sit", "My grandson wants to sit next to me"]),
    'barbell': (["I want to do my arm strengthening routine with weights", "Take me to the weight bar for training"],
                ["It's time for my bench press session", "I'd like to train my biceps with the bar"]),
    'tablet': (["I want to watch a movie on my tablet", "I need to check the news on my touchscreen device"],
               ["Let me join the online meeting on the tablet", "I'd like to read my e-book on the tablet"]),
    'vase': (["I bought new flowers and want to put them with the others", "The roses look thirsty"],
             ["I want to smell the flowers", "Let me arrange the flowers in their pot"]),
    'seasoning box': (["The pasta is too bland, I need pepper", "Where are my spices?"],
                      ["I want to add oregano to the pizza", "The beans need some seasoning"]),
    'dish rack': (["I need a dry cup for my tea", "Where can I put this wet plate to dry?"],
                  ["Let me get a clean bowl for the cereal", "The washed glasses must be put to drain"]),
    'kitchen utensils': (["I need a spatula to flip the pancake", "Where is a wooden spoon?"],
                         ["I need tongs for the salad", "Let me grab a whisk for the eggs"]),
    'red box': (["My pills are kept in the red container", "I keep my insulin pens in the red box"],
                ["The first-aid kit is in the red box", "My blood pressure monitor is stored in the red crate"]),
    'blue box': (["I keep the TV remote batteries in the blue box", "My phone cable is in the blue container"],
                 ["The spare keys are in the blue box", "My hearing aid batteries are in the blue crate"]),
    'yellow bottle': (["I need a drink of water from my yellow bottle", "My mouth is dry, take me to the yellow flask"],
                      ["Where is the yellow water bottle? I'm thirsty", "I want a sip from the yellow bottle"]),
    'green bottle': (["My hands are dirty, I need the green gel bottle", "I need disinfectant for my hands"],
                     ["Where is the green bottle of alcohol gel?", "I want to clean my hands with the green bottle"]),
    'orange basket': (["I want to drop these socks in the laundry basket", "Where do the dirty clothes go?"],
                      ["Put the used shirts in the orange laundry basket", "I need the orange basket for the laundry"]),
    'white basket': (["I need a fresh towel after my shower", "Where are the folded towels?"],
                     ["Let me get a clean towel from the white basket", "I want the white basket with the clean linen"]),
}
# modelos de frase por conjunto: {n} nome do objeto; {r} cômodo do objeto; {u} cômodo onde o usuário está
T = {
    'class': (["Please take me to the {n}", "Can you bring me over to the {n}?", "I'd like to go to the {n}",
               "I'm in the {u}, take me to the {n}"],
              ["Drive me to the {n}, please", "Could we go see the {n}?", "Bring me close to the {n}",
               "We are in the {u} now; go to the {n}"]),
    'spatial': (["Take me to the {n} that is in the {r}", "Go to the {n} in the {r}", "I want the {n} from the {r}"],
                ["Drive to the {r} and find the {n}", "Bring me to the {n} located in the {r}", "Find the {n} inside the {r}"]),
    'yesterday': (["Where was the {n} yesterday? Take me there", "Go to the place the {n} was yesterday"],
                  ["Take me to where I saw the {n} yesterday", "Bring me to yesterday's spot of the {n}"]),
    'days_ago': (["Take me to where the {n} was {k} days ago", "Go where the {n} was {kw} days ago"],
                 ["Bring me to the place the {n} stood {k} days ago", "Where was the {n} {kw} days ago? Take me there"]),
    'before_yesterday': (["Where was the {n} the day before yesterday?"], ["Take me to where the {n} was the day before yesterday"]),
    'habit': (["Take me to where the {n} is normally kept", "Where does the {n} usually stay? Go there"],
              ["Bring me to the {n}'s usual spot", "Go to where we typically keep the {n}"]),
    'return': (["Has the {n} been put back in its usual place? Take me to it", "Go to the {n}, I think it is back where it belongs"],
               ["Is the {n} back where it usually is? Go there", "Take me to the {n}; it should be back in its normal place"]),
}


def make(split, n, rng):
    s = 0 if split == 'dev' else 1; out = []
    fams = ['class', 'attribute', 'spatial', 'indirect', 'spatiotemporal']
    per = n // len(fams); cyc = {f: [] for f in fams}

    def nxt(f, pool):
        if not cyc[f]:
            cyc[f] = rng.sample(pool, len(pool))
        return cyc[f].pop()
    attr = [x for x in NAMES if O[x].get('attribute')]
    for i in range(per):
        for f in fams:
            o = nxt(f, attr if f == 'attribute' else NAMES); nm = O[o]['noun']; room = None; tm = {'kind': 'now'}; sub = ''
            if o == 'kitchen utensils' and rng.random() < 0.5:
                nm = 'kitchen utensils'      # nome de objeto que contém um cômodo: não é o cômodo do objeto
            r = rng.choice(ROOMS); u = rng.choice(ROOMS)
            if f in ('class', 'attribute'):
                text = rng.choice(T['class'][s]).format(n=nm, u=u)
            elif f == 'spatial':
                text = rng.choice(T['spatial'][s]).format(n=nm, r=r); room = r
            elif f == 'indirect':
                text = rng.choice(IND[o][s])
            else:
                sub = rng.choice(['yesterday', 'days_ago', 'before_yesterday', 'habit', 'return'])
                k = rng.randint(2, 5)
                text = rng.choice(T[sub][s]).format(n=nm, k=k, kw=WORDS[k])
                tm = {'yesterday': {'kind': 'yesterday'}, 'days_ago': {'kind': 'days_ago', 'k': k},
                      'before_yesterday': {'kind': 'days_ago', 'k': 2}, 'habit': {'kind': 'usual'},
                      'return': {'kind': 'now'}}[sub]
            out.append(dict(id=f'{split}_{len(out):03d}', split=split, family=f, sub=sub, text=text,
                            gt=dict(target=o, room=room, time=tm)))
    return out


rng = random.Random(2026)
R = make('dev', 100, rng) + make('test', 200, rng)
for i in map(json.loads, open(PILOT)):
    sub = i.get('sub', ''); room = None
    if i['family'] == 'spatial':
        room = next((x for x in ROOMS if f'in the {x}' in i['text'].lower()), None)
    tm = {'yesterday': {'kind': 'yesterday'}, 'habit': {'kind': 'usual'}, 'return': {'kind': 'now'}}.get(sub, {'kind': 'now'})
    if sub == 'k_days_ago':
        tm = {'kind': 'days_ago', 'k': int(i['text'].split(' days ago')[0].split()[-1])}
    R.append(dict(id=f"pil_{i['id']}", split='piloto', family=i['family'], sub=sub, text=i['text'],
                  gt=dict(target=i['target'], room=room, time=tm)))
texts = [r['text'] for r in R if r['split'] != 'piloto']
assert not set(texts) & {r['text'] for r in R if r['split'] == 'piloto'}, 'frase repetida do piloto'
with open(OUT, 'w') as f:
    for r in R:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(R), 'instruções;', {s: sum(r['split'] == s for r in R) for s in ('dev', 'test', 'piloto')},
      'sha256', hashlib.sha256(open(OUT, 'rb').read()).hexdigest()[:16])
