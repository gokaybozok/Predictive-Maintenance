from setuptools import setup, find_packages

setup(
    name="bedas_predictive_maintenance",
    version="1.0.0",
    author="Gökay",
    author_email="",
    description="BEDAŞ Predictive Maintenance System - AI-powered transformer health monitoring",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "xgboost>=1.5.0",
        "imbalanced-learn>=0.9.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "plotly>=5.10.0",
        "streamlit>=1.20.0",
        "joblib>=1.1.0",
        "tqdm>=4.64.0",
        "openpyxl>=3.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
        ],
        "deep_learning": [
            "tensorflow>=2.10.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "bedas-train=main:main",
        ],
    },
)
