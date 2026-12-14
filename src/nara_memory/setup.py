from setuptools import setup

setup(
    name='nara_memory', version='0.1.0', packages=['nara_memory'],
    data_files=[('share/ament_index/resource_index/packages', ['resource/nara_memory']),
                ('share/nara_memory', ['package.xml'])],
    install_requires=['setuptools'], zip_safe=True, license='GPL-3.0-only',
    entry_points={'console_scripts': ['find_and_go = nara_memory.find_and_go:main', 'bt_executor = nara_memory.bt_executor:main']},
)
