import os
from glob import glob
from setuptools import setup

name = 'vla_rag_nav'
setup(
    name=name, version='0.1.0', packages=[name],
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + name]),
                ('share/' + name, ['package.xml'])] +
               [(os.path.join('share', name, d), [f for f in glob(d + '/*') if os.path.isfile(f)]) for d in ('launch', 'config', 'worlds', 'maps', 'models', 'models/nara_meshes')],
    install_requires=['setuptools'], zip_safe=True, license='MIT',
    maintainer='Marlovich Vaz Dantas', maintainer_email='20262640020@ifba.edu.br',
    description='Navegacao por linguagem com RAG e ancoragem visual',
    entry_points={'console_scripts': [
        'memory_builder = vla_rag_nav.memory_builder:main',
        'scan_filter = vla_rag_nav.scan_filter:main',
        'agent = vla_rag_nav.agent:main',
        'tour = vla_rag_nav.tour:main',
        'run_trials = vla_rag_nav.run_trials:main']},
)
