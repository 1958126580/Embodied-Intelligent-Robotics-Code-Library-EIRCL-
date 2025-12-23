#!/usr/bin/env python3
"""
EIRCL - Embodied Intelligent Robotics Code Library
===================================================

Setup script for installation.

Installation:
    pip install -e .

With GPU support:
    pip install -e ".[gpu]"

With all extras:
    pip install -e ".[all]"
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text()
else:
    long_description = "EIRCL - Embodied Intelligent Robotics Code Library"

# Core dependencies
install_requires = [
    "numpy>=1.20.0",
]

# Optional dependencies
extras_require = {
    "gpu": [
        "cupy>=10.0.0",
    ],
    "scientific": [
        "scipy>=1.7.0",
    ],
    "dev": [
        "pytest>=7.0.0",
        "pytest-cov>=3.0.0",
        "black>=22.0.0",
        "mypy>=0.950",
    ],
    "docs": [
        "sphinx>=4.0.0",
        "sphinx-rtd-theme>=1.0.0",
    ],
}

# All extras
extras_require["all"] = list(set(
    dep for deps in extras_require.values() for dep in deps
))

setup(
    name="eircl",
    version="1.0.0",
    author="EIRCL Development Team",
    author_email="eircl@example.com",
    description="Embodied Intelligent Robotics Code Library for IVA-conscious humanoids",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/eircl/eircl",
    packages=find_packages(exclude=["tests*", "examples*", "docs*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires=">=3.8",
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        "console_scripts": [
            "eircl-demo=examples.simulated_kirk:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
