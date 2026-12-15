# Third-party notices

## efficient-kan (vendored)

`src/kans/efficient_kan.py` contains, verbatim, the file
`src/efficient_kan/kan.py` from:

- Repository: https://github.com/Blealtan/efficient-kan
- Commit: `7b6ce1c87f18c8bc90c208f6b494042344216b11` (2024-07-03)
- License: MIT

No upstream line is modified; one helper method (our own code, marked in the
file) is attached after the class definitions. The prior work's released
`KANLinear` (github.com/marufur-cs/AAAI26, commit `78d8394`) matches this
upstream class line for line, apart from blank lines and one added helper
(`get_activation_support`); numerical equivalence is recorded in
`results/vendored_equivalence.json`. That repository carries no license, so no
code from it is redistributed here: its benchmark is reproduced by cloning it
separately (see README), and the vendored implementation comes exclusively
from the MIT-licensed upstream above.

Upstream license text:

```
MIT License

Copyright (c) 2024 Huanqi Cao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## pykan (dependency, not vendored)

`pykan` 0.2.8 is installed from PyPI (MIT license) and is not redistributed
in this bundle.
