from pathlib import Path
from setuptools import find_packages, setup

README_PATH = Path(__file__).resolve().parent / "README.md"
LONG_DESCRIPTION = (
    README_PATH.read_text(encoding="utf-8")
    if README_PATH.is_file()
    else "Reinforcement learning fall-recovery training package for the TRON1 wheel-foot robot."
)

setup(
    name="getup_gym",
    version="1.0.0",
    description="Reinforcement Learning Fall-Recovery Training Package for TRON1 Wheel-Foot Robot",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    license="BSD-3-Clause",
    packages=find_packages(),
    install_requires=[
        "matplotlib",
        "tensorboard>=1.15",
        "onnx",
        "isaacgym-stubs",
        "pandas",
        "scikit-learn",
        "tqdm",
        "torch",
        "numpy",
    ],
    python_requires=">=3.8",
)
