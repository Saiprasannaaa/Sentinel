from setuptools import setup, find_packages

setup(
    name="sentinel-ai",
    version="0.1.0",
    author="Sai Prasanna",
    description="SENTINEL: Self-Explaining Notifier for Tabular Intelligence",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "anthropic>=0.25.0",
    ],
    extras_require={
        "openai": ["openai>=1.0.0"],
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.0.0"],
        "notebook": ["jupyter>=1.0.0", "matplotlib>=3.7.0", "seaborn>=0.12.0"],
    },
)
