from glob import glob

from setuptools import find_packages, setup

package_name = "estun_hand_teleop"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    package_data={package_name: ["models/*.task"]},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "gesture_twist_node = estun_hand_teleop.gesture_twist_node:main",
            "position_twist_node = estun_hand_teleop.position_twist_node:main",
        ],
    },
)
