# filepath: /src/cultivars_engine/__about__.py
#
# Copyright (c) 2026 Nikhil Sunder and John Bernardin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
r"""Package metadata: the single source of the version and the identity strings.

The build reads ``__version__`` from this file (``[tool.hatch.version]``
in ``pyproject.toml`` points here), so the version of the distribution
and the version of the installed package agree by construction; bump
it here and nowhere else. The documentation build imports the same
name for its release string. The remaining names are the identity
strings the distribution metadata and the documentation share: title,
one-line and long descriptions, authors, licence, and the repository
and documentation URLs.

The version follows PEP 440. Every cultivars release pins exactly one
release of the engine, so a change of this string is also a change of
what cultivars must depend on.

Note:
    The build reads the file as text, without importing the package.
    ``from cultivars_engine.__about__ import __version__`` does import
    the package, and with it ``numpy`` and ``scipy``. The names are not
    re-exported: ``cultivars_engine.__version__`` does not exist.

Example:
    >>> import re
    >>> import cultivars_engine
    >>> from cultivars_engine.__about__ import __license__, __title__, __version__
    >>> __title__, __license__
    ('cultivars-engine', 'MIT')
    >>> bool(re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?", __version__))
    True
    >>> hasattr(cultivars_engine, "__version__")
    False
"""

__title__ = "cultivars-engine"
__description__ = (
    "The numerical engine behind cultivars: primitives, state-space substrates, estimators,"
    " samplers and result records for research-grade time series econometrics."
)
__summary__ = "The numerical engine behind cultivars."
__version__ = "0.0.7"
__copyright__ = "Copyright (c) 2026 Nikhil Sunder and John Bernardin"
__author__ = "Nikhil Sunder and John Bernardin"
__email__ = "nsunder724@gmail.com, jbbernardin725@gmail.com"
__license__ = "MIT"
__repository__ = "https://github.com/nikhilxsunder/cultivars-engine"
__docs__ = "https://nikhilxsunder.github.io/cultivars-engine"
