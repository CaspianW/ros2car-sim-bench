class ArmPosition:
    class Request:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)

    class Response:
        def __init__(self, success=True, message="ok"):
            self.success = bool(success)
            self.message = str(message)
