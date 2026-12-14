"""Corpus sintetico de preferencias (estrutura e formula do TFM de Fagoaga Ariztegui), com desenho que separa filtro e contexto.
U00 e so de desenvolvimento. A preferencia depende de (usuario, tarefa); metade das consultas nao traz pista textual da tarefa."""
import json, random, os
rng = random.Random(20261208)
OBJ = {'television': dict(rooms=['bedroom', 'living room'], tasks=['news', 'movie'], cued=['I want to catch up on the news', 'I would like to see a movie'], uncued='Take me to the television'),
       'exercise ball': dict(rooms=['bedroom', 'gym'], tasks=['stretching', 'workout'], cued=['I need to stretch my back', 'Time for my workout on the ball'], uncued='Take me to the exercise ball'),
       'trash can': dict(rooms=['bedroom', 'living room'], tasks=['paper', 'food waste'], cued=['I have some old paper to throw away', 'I need to get rid of these food leftovers'], uncued='Take me to the trash can')}
DIS = [('sofa', 'reading', 'Sat on the sofa to read.', 'Prefers good light.'), ('refrigerator', 'snack', 'Went to the refrigerator for a snack.', 'Prefers short trips.'),
       ('bed', 'nap', 'Went to the bed for a nap.', 'Prefers silence.'), ('dining table', 'lunch', 'Went to the dining table for lunch.', 'Prefers wide passages.')]
M, Q = [], []
def add(u, loc, task, goal, obs, act, out, pref, room=None):
    i = f'P{len(M) + 1:03d}'; M.append(dict(id=i, user_id=u, location=loc, task=task, goal=goal, room=room,
        text=f'User {u}. Location: {loc}. Task: {task}. Goal: {goal}. Observation: {obs} Action: {act} Outcome: {out} Preference: {pref}'))
for u in ('U00', 'U01', 'U02', 'U03'):
    for o, s in OBJ.items():
        r0 = rng.choice(s['rooms']); same = rng.random() < 0.4
        pref = [r0, r0 if same else [r for r in s['rooms'] if r != r0][0]]
        for t, r in zip(s['tasks'], pref):
            add(u, rng.choice(['kitchen', 'hallway', 'living room']), t, o, f'The {o} in the {r} was free.', f'Went to the {o} in the {r}.', 'Comfortable.', f'For {t}, prefers the one in the {r}.', r)
        bad = [r for r in s['rooms'] if r != pref[0]][0]; 
        if pref[1] != bad: add(u, 'hallway', s['tasks'][0], o, f'The {o} in the {bad} was hard to reach.', f'Went to the {o} in the {bad}.', 'Uncomfortable, asked to leave.', f'Dislikes the one in the {bad}.', bad)
        for j, (t, r) in enumerate(zip(s['tasks'], pref)):
            for cued in (True, False):
                Q.append(dict(id=f'Q{len(Q) + 1:03d}', split='dev' if u == 'U00' else 'test', user_id=u, location='hallway', task=t, goal=o, object=o, query=s['cued'][j] if cued else s['uncued'], cued=cued, same_room_for_both_tasks=same, preferred_room=r))
    for g, t, a, p in DIS: add(u, rng.choice(['kitchen', 'hallway', 'living room']), t, g, 'Path was clear.', a, 'Comfortable.', p)
json.dump(dict(memories=M, queries=Q), open(os.path.expanduser('~/work/v2_nara/pkg/prefs.json'), 'w'), indent=1)
t = [q for q in Q if q['split'] == 'test']; print(len(M), 'memorias;', len(Q), 'consultas;', len(t), 'de teste;', sum(not q['same_room_for_both_tasks'] for q in t), 'com preferencia que muda com a tarefa')
