class FrameCueError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class MissingAsset(FrameCueError):
    def __init__(self, message="The original is no longer in this workspace."):
        super().__init__(message, 404)


class EvidenceError(FrameCueError):
    def __init__(self, message):
        super().__init__(message, 422)
