from setuptools import setup

with open("requirements.txt") as f:
    REQUIRED = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="deepfit-v2",
    version="2.0.0",
    description="DeepFit-V2: A Foundation Model for K- and L-Edge X-ray Absorption Spectroscopy Fine-Tuned on Experimental Database",
    author="Kirill Kulaev, Bogdan Protsenko",
    packages=["model"],
    package_data={"model": ["weights/*.pt"]},
    include_package_data=True,
    install_requires=REQUIRED,
    python_requires=">=3.10",
    license="Apache 2.0",
)
