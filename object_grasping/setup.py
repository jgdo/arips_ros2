from setuptools import find_packages, setup


setup(
    name="object_grasping",
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/object_grasping"]),
        ("share/object_grasping", ["package.xml"]),
        ("share/object_grasping/launch", ["launch/grasp_demo.launch.py",
                                         "launch/object_skills.launch.py"]),
        ("share/object_grasping/scripts", ["scripts/setup_models.sh"]),
    ],
    install_requires=["setuptools"],
    entry_points={
        "console_scripts": [
            "grasp_ui = object_grasping.app:main",
            "skill_server = object_grasping.skill_server:main",
            "detection_node = object_grasping.detection_node:main",
            "correspondence_node = object_grasping.correspondence_node:main",
        ],
    },
)
