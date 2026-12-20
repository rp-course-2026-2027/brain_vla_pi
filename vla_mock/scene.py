"""Run the shared ROS bridge with the initial conditions for one transfer."""
import argparse
from pathlib import Path
from subprocess import Popen
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.executors import ExternalShutdownException
from sortbot_ros.youbot_bridge import Bridge

from .workcell import ARMS, NAMESPACE, ROBOT, fixture_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    rclpy.init(args=["--ros-args", "-r", f"__ns:={NAMESPACE}",
                    "-p", f"robot:={ROBOT}", "-p", "profile:=dual"])
    bridge = Bridge()
    sim = bridge.sim
    pick, target, yaw = fixture_positions(sim, bridge.platform, args.arm)
    # Pose setup before the ROS executor and physics timer start.
    cube_joint = int(sim.model.body("cube").jntadr[0])
    sim.data.joint(cube_joint).qpos[:] = np.r_[pick, np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
    sim.model.site("target").pos[:2] = target[:2]
    sim.sync()
    description = ET.tostring(bridge.platform.urdf, encoding="unicode")
    publisher = Path(get_package_prefix("robot_state_publisher")) / "lib/robot_state_publisher/robot_state_publisher"
    with Popen([str(publisher), "--ros-args",
                "-r", f"__ns:={NAMESPACE}", "-p", "use_sim_time:=true",
                "-p", f"robot_description:={description}"]) as state_publisher:
        try:
            rclpy.spin(bridge)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            if state_publisher.poll() is None:
                state_publisher.terminate()
            bridge.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
