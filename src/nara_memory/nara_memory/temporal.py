"""Filtros temporais a partir da forma estruturada que o LLM devolve (JSON validado; ver schema.py).

O LLM só classifica a referência temporal; a conta de dias é feita aqui, de forma determinística.
"""

def days_filter(ref, query_day, habit_min=None):
    """ref: {'kind': 'now'|'yesterday'|'days_ago'|'usual', 'k': int}. Devolve os dias da memória a consultar."""
    kind = ref.get('kind', 'now')
    if kind == 'now':
        return [query_day]
    if kind == 'yesterday':
        return [query_day - 1] if query_day > 1 else []
    if kind == 'days_ago':
        d = query_day - int(ref.get('k', 1))
        return [d] if d >= 1 else []
    if kind == 'usual':
        return list(range(1, query_day + 1))       # todos os dias; o local mais frequente decide (vote_location)
    raise ValueError(f'referência temporal desconhecida: {kind}')


def vote_location(hits_by_day, radius=0.6):
    """Local habitual: agrupa as posições do alvo por dia e devolve o grupo presente em mais dias distintos."""
    pts = [(d, p) for d, ps in hits_by_day.items() for p in ps]
    best, best_days = None, -1
    for d0, p0 in pts:
        days = {d for d, p in pts if ((p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2) ** 0.5 <= radius}
        if len(days) > best_days:
            best, best_days = p0, len(days)
    return best, best_days
