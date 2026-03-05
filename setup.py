from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="jalaift",
    version="0.1.0",
    author="JALAIFT Contributors",
    description="Just An Little AI For Training — A model-agnostic AI base framework.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/JALAIFT",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[],  # Zero hard dependencies by design.
    extras_require={
        "dev": ["pytest", "black", "mypy"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="ai machine-learning framework base training memory plugins",
)
