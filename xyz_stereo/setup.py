from setuptools import find_packages, setup


setup(
    name="xyz_stereo",
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/xyz_stereo"]),
        ("share/xyz_stereo", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["stereo_cloud = xyz_stereo.node:main"]},
)
