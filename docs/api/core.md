# Core

Core value types and exceptions.

- `tg.Categories(names, *, colors=None)` stores category names in integer code order. `encode` maps missing values to `-1` (`int64`); `decode` maps `-1` to `None`.
- `tg.Grid(origin, size, count)` defines an axis-aligned 3D grid with `origin` at the minimum corner of cell `(0, 0, 0)`. Cells run `x` fastest, then `y`, then `z`, so `values.reshape(grid.shape)` indexes `[iz, iy, ix]`.
- `tg.TransiogramsError` is the base exception. `tg.InvalidInput` subclasses `ValueError`, and `tg.ConvergenceError` subclasses `RuntimeError`.

::: transiograms.Categories

::: transiograms.Grid

::: transiograms.TransiogramsError

::: transiograms.InvalidInput

::: transiograms.ConvergenceError
