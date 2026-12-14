#!/usr/bin/env python3
"""Ajusta os modelos AWS para o Gazebo Harmonic: remove inercias invalidas (modelos estaticos) e <meta>."""
import sys, glob, re
for f in glob.glob(sys.argv[1] + '/*/model.sdf'):
    s = open(f, encoding='utf-8', errors='ignore').read()
    s = re.sub(r'<inertial>.*?</inertial>', '', s, flags=re.S)
    s = re.sub(r'<meta>.*?</meta>', '', s, flags=re.S)
    open(f, 'w', encoding='utf-8').write(s)
