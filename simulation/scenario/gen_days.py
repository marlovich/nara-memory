#!/usr/bin/env python3
"""Gera o roteiro de 7 dias (onde cada objeto-alvo está em cada dia) e as instruções congeladas.

Uso: python gen_days.py spots.yaml objects.yaml --seed 11 --days 7 --query-days 3 --out W1
Saída: W1/days.json, W1/instructions_dayN.jsonl e W1/manifest.json (hashes SHA-256).

Regras (proposta_A_sim_real_e_dias.md, seção 4):
- cada alvo tem um local habitual, ocupado em pelo menos 4 dos 7 dias;
- de 3 a 5 alvos mudam de lugar a cada dia em relação ao dia anterior;
- pelo menos um alvo por mundo faz habitual -> desvio -> habitual (família "retorno");
- a iluminação alterna manhã e tarde.
"""
import argparse, hashlib, json, os, random
import yaml

FAMILIES = ["class", "attribute", "spatial", "spatiotemporal", "indirect"]
ST_SUB = ["yesterday", "k_days_ago", "habit", "return"]


def load(p):
    with open(p) as f:
        return yaml.safe_load(f)


def schedule(objs, spots, days, rng, min_habit=4, moves=(3, 5)):
    """days x objeto -> spot. Cada objeto só usa spots compatíveis com seu tipo (chão ou superfície)."""
    names = list(objs)
    ok = {o: [s for s in spots if spots[s]["kind"] in objs[o]["kinds"]] for o in names}
    for _ in range(2000):
        used = set(); habit = {}
        for o in rng.sample(names, len(names)):
            free = [s for s in ok[o] if s not in used]
            if not free:
                break
            habit[o] = rng.choice(free); used.add(habit[o])
        if len(habit) < len(names):
            continue
        plan = [dict(habit)]
        good = True
        for d in range(1, days):
            prev = plan[-1]; cur = dict(prev)
            k = rng.randint(*moves)
            # prioriza devolver ao habitual quem está fora, para gerar "retorno"
            away = [o for o in names if prev[o] != habit[o]]
            movers = rng.sample(away, min(len(away), k // 2)) if away else []
            movers += rng.sample([o for o in names if o not in movers], k - len(movers))
            for o in movers:
                occupied = set(cur.values()) - {cur[o]}
                if prev[o] != habit[o] and habit[o] not in occupied:
                    cur[o] = habit[o]
                else:
                    cand = [s for s in ok[o] if s not in occupied and s != prev[o]]
                    if not cand:
                        good = False; break
                    cur[o] = rng.choice(cand)
            if not good:
                break
            plan.append(cur)
        if not good:
            continue
        counts = {o: sum(p[o] == habit[o] for p in plan) for o in names}
        returns = [o for o in names if any(plan[i][o] == habit[o] and plan[i + 1][o] != habit[o]
                   and any(plan[j][o] == habit[o] for j in range(i + 2, days)) for i in range(days - 2))]
        if min(counts.values()) >= min_habit and returns:
            return habit, plan
    raise RuntimeError("roteiro inviável com estas restrições; aumente os spots")


def instructions(objs, spots, habit, plan, qday, n_per_family, rng):
    """Instruções consultadas ao fim do dia qday (1-indexado), com gabarito do spot-meta."""
    t = qday - 1; out = []; names = list(objs)

    def add(fam, sub, o, text, goal_day):
        sp = plan[goal_day][o]
        out.append(dict(family=fam, sub=sub, target=o, text=text, query_day=qday, goal_day=goal_day + 1,
                        goal_spot=sp, goal_room=spots[sp]["room"], goal_xy=spots[sp]["xy"]))

    def cycle(pool):
        # alvos equilibrados: percorre a lista embaralhada antes de repetir um alvo
        while True:
            for x in rng.sample(pool, len(pool)):
                yield x
    cyc = {f: cycle(names) for f in FAMILIES}
    cyc["attribute"] = cycle([x for x in names if objs[x].get("attribute")] or names)
    for _ in range(n_per_family):
        o = next(cyc["class"]); a = objs[o]
        add("class", "", o, rng.choice(a["explicit"]), t)
        o = next(cyc["attribute"])
        add("attribute", "", o, rng.choice(objs[o]["attribute"]), t)
        o = next(cyc["spatial"]); r = spots[plan[t][o]]["room"]
        add("spatial", "", o, f"Take me to the {objs[o]['noun']} in the {r}", t)
        o = next(cyc["indirect"])
        add("indirect", "", o, rng.choice(objs[o]["indirect"]), t)
        o = next(cyc["spatiotemporal"])
        # espaço-temporal: só subfamílias possíveis no dia da consulta
        subs = [s for s in ST_SUB if (s == "yesterday" and t >= 1) or (s == "k_days_ago" and t >= 2)
                or (s in ("habit", "return") and t >= 2)]
        s = rng.choice(subs); n = objs[o]["noun"]
        if s == "yesterday":
            o = rng.choice([x for x in names if plan[t][x] != plan[t - 1][x]] or names); n = objs[o]["noun"]
            add("spatiotemporal", s, o, f"Take me to where the {n} was yesterday", t - 1)
        elif s == "k_days_ago":
            k = rng.randint(2, t); n = objs[o]["noun"]
            add("spatiotemporal", s, o, f"Take me to where the {n} was {k} days ago", t - k)
        elif s == "habit":
            d = next(i for i in range(t + 1) if plan[i][o] == habit[o])
            add("spatiotemporal", s, o, f"Take me to where the {n} is usually kept", d)
        else:
            add("spatiotemporal", s, o, f"Is the {n} back in its usual place? Take me there", t)
    return out


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spots"); ap.add_argument("objects")
    ap.add_argument("--seed", type=int, default=11); ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--query-days", type=int, nargs="+", default=[3])
    ap.add_argument("--per-family", type=int, default=12); ap.add_argument("--out", default="W1")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    spots, objs = load(a.spots), load(a.objects)
    habit, plan = schedule(objs, spots, a.days, rng)
    os.makedirs(a.out, exist_ok=True)
    light = ["morning" if d % 2 == 0 else "afternoon" for d in range(a.days)]
    days = dict(seed=a.seed, habit=habit, light=light, days=plan)
    json.dump(days, open(f"{a.out}/days.json", "w"), indent=1)
    files = [f"{a.out}/days.json"]
    for q in a.query_days:
        ins = instructions(objs, spots, habit, plan, q, a.per_family, random.Random(a.seed * 100 + q))
        p = f"{a.out}/instructions_day{q}.jsonl"
        with open(p, "w") as f:
            for i, x in enumerate(ins):
                f.write(json.dumps(dict(id=f"d{q}_{i:03d}", **x)) + "\n")
        files.append(p)
    json.dump({os.path.basename(p): sha(p) for p in files}, open(f"{a.out}/manifest.json", "w"), indent=1)
    print("habitual:", sum(1 for o in objs), "alvos;", "dias:", a.days, "; arquivos:", files)


if __name__ == "__main__":
    main()
