class Image:
    def __init__(self, width=0, height=0, encoding="yuv422_yuy2", step=0, data=b""):
        self.width = int(width)
        self.height = int(height)
        self.encoding = str(encoding)
        self.step = int(step)
        self.data = data
