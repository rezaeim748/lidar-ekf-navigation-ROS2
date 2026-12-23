from glob import glob
import os
from setuptools import find_packages, setup

package_name = "navlab_py"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Mohammadreza Rezaei",
    maintainer_email="rezaeim748@users.noreply.github.com",
    description="2D EKF localization, ATE/RPE trajectory evaluator, and ROS 2 simulation scenarios.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "ekf_node = navlab_py.ekf_node:main",
            "evaluator_node = navlab_py.evaluator_node:main",
        ],
    },
)
