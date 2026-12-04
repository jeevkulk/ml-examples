from setuptools import find_namespace_packages, setup


setup(
    name="ml-examples",
    version="0.1.0",
    description="Machine learning example projects",
    python_requires=">=3.9",
    packages=find_namespace_packages(
        include=[
            "supervised_learning",
            "supervised_learning.*",
            "unsupervised_learning",
            "unsupervised_learning.*",
        ]
    ),
    install_requires=["scikit-learn>=1.0"],
    data_files=[("data", ["data/training_emails.csv"])],
    entry_points={
        "console_scripts": [
            "spam-classifier=supervised_learning.spam_classifier:main",
        ]
    },
)
