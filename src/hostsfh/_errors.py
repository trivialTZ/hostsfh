"""Exceptions shared by the package."""


class UserError(ValueError):
    """Something the user can correct: a wrong value, key, column or file.

    The command line prints it as one line and exits with status 2.
    """
