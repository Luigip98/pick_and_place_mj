from setuptools import setup, find_packages

setup(
    name='graspnet',
    version='1.0.0',
    packages=['models', 'dataset', 'utils'],  # cartelle con __init__.py
    install_requires=[
        'torch',
        'numpy',
        'open3d',
        'scipy',
        'Pillow',
    ],
)