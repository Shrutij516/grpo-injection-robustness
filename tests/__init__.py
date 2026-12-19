# Makes tests/ a regular package, so `from tests.helpers import ...` finds this
# folder even when another installed package also provides a top-level `tests`
# (as on Colab). Without this file, tests/ is a namespace package and loses to it.
