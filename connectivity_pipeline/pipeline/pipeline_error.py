""""PipelineError."""


class PipelineResultsError(Exception):
    """Exception raised when invalid pipeline results are encountered."""
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)
