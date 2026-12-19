"""python -m gemini_imagegen: the same as the gemini-imagegen command."""

import sys

from .cli import main

sys.exit(main())
