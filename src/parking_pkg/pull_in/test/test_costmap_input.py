"""Regression: actual PullInServer must receive both Nav2 costmap QoS variants."""
import os
import time

import pytest
pytest.importorskip('nav2_msgs')
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, DurabilityPolicy
from nav_msgs.msg import OccupancyGrid
from pull_in.pull_in_server import PullInServer


@pytest.mark.parametrize('durability',[DurabilityPolicy.VOLATILE,DurabilityPolicy.TRANSIENT_LOCAL])
def test_costmap_arrives_with_nav2_publisher_qos(monkeypatch,durability):
    monkeypatch.setenv('ROS_DOMAIN_ID',str(190+os.getpid()%10))
    monkeypatch.setenv('ROS_LOCALHOST_ONLY','1')
    monkeypatch.setenv('ROS_LOG_DIR','/tmp/parking-costmap-test-logs')
    rclpy.init()
    server=PullInServer()
    source=rclpy.create_node('costmap_input_regression')
    pub=source.create_publisher(OccupancyGrid,'/local_costmap/costmap',
                               QoSProfile(depth=1,durability=durability))
    executor=SingleThreadedExecutor()
    executor.add_node(server);executor.add_node(source)
    try:
        grid=OccupancyGrid()
        grid.header.frame_id='odom'
        grid.info.resolution=.1;grid.info.width=2;grid.info.height=2
        grid.info.origin.orientation.w=1.
        grid.data=[0,0,0,100]
        deadline=time.monotonic()+5.
        while server.costmap is None and time.monotonic()<deadline:
            grid.header.stamp=source.get_clock().now().to_msg()
            pub.publish(grid)
            executor.spin_once(timeout_sec=.05)
        assert server.costmap is not None, 'Actual subscription did not match Nav2 publisher'
        assert server.grid()[4]==grid.data
    finally:
        executor.shutdown()
        server.destroy_node();source.destroy_node();rclpy.shutdown()
