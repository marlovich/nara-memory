"""Cômodos como polígonos no referencial do mapa, lidos de YAML (vale para o mundo simulado e para o laboratório real).

Formato: {nome: [[x, y], ...]} em metros. Um ponto fora de todos os polígonos fica com o cômodo 'unknown'.
"""
import yaml
import numpy as np


def _inside(pt, poly):
    x, y = pt; inside = False; n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


class Rooms:
    def __init__(self, polys):
        self.polys = {k: [tuple(p) for p in v] for k, v in polys.items()}

    @classmethod
    def load(cls, path):
        return cls(yaml.safe_load(open(path)))

    def of(self, x, y):
        for name, poly in self.polys.items():
            if _inside((x, y), poly):
                return name
        return 'unknown'

    def names(self):
        return list(self.polys)

    def centroid(self, name):
        return tuple(np.mean(np.array(self.polys[name]), axis=0))
