from setuptools import find_packages, setup

setup(
    name="hand_demos",
    version="1.0",
    packages=find_packages(),
    install_requires=[
        "hydra-core",
        "gradio",
        "openai",
        "opencv-python-headless",
        "matplotlib",
        "wandb",
        "numpy",
        "seaborn",
        "ruff",
    ],
)
