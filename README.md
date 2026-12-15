# Dependencies:

* [Rust](https://rustup.rs/) 
* [python](https://www.python.org/) 
  * [`matplotlib`](https://pypi.org/project/matplotlib/)
  * [`numpy`](https://pypi.org/project/numpy/)

# Documentation:

[docs.rs/komunikilo](https://docs.rs/komunikilo/latest/komunikilo/)

## Updating Rust callers to 0.2

The Rust functions that accept a Python interpreter or return a NumPy array
now use `pyo3` and `numpy` 0.30. Use matching versions of both crates in
downstream code and call `Python::attach` in place of `Python::with_gil`.
The Python package names and function names are unchanged.

# To create the graphics.

```bash
cargo test  # And check the `/tmp/` directory
            # in your favourite file explorer.
```

# To create **all** the graphics.
```bash
cargo test -- --include-ignored
```
