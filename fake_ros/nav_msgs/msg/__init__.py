from geometry_msgs.msg import Point, Quaternion


class Pose:
    def __init__(self, position=None, orientation=None):
        self.position = position if position is not None else Point()
        self.orientation = orientation if orientation is not None else Quaternion()


class PoseWithCovariance:
    def __init__(self, pose=None):
        self.pose = pose if pose is not None else Pose()


class Odometry:
    def __init__(self, pose=None):
        self.pose = pose if pose is not None else PoseWithCovariance()
