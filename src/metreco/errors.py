"""Exceptions raised by metreco."""


class MetrecoError(Exception):
    """Base class of the metreco errors."""


class ConfigError(MetrecoError, ValueError):
    """A configuration file or value is invalid."""


class DeviceError(MetrecoError, RuntimeError):
    """The requested compute device cannot be used."""


class BackendError(MetrecoError, ImportError):
    """An optional package needed for this operation is not installed."""


class NoEventsError(MetrecoError, ValueError):
    """There are no events to process."""
