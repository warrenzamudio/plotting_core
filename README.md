# plotting_core

Reusable interactive plotting/navigation helpers for Matplotlib.

`plotting_core` centralizes the shared UX used across this repo:

- Wheel zoom around cursor
- `Shift + Left drag` pan
- `Ctrl + Left drag` rectangle zoom
- `R` reset zoom
- Optional nearest-point selection and info-box display

## Dependencies

- Python `>=3.10`
- `numpy >= 1.24`
- `matplotlib >= 3.7`
- Notebook extras (optional): `ipympl`, `jupyterlab`, `ipykernel`

## Install

### 1) Local editable install (recommended while developing)

```bash
pip install -e /absolute/path/to/microstructure-alignment/plotting_core
```

For notebook examples:

```bash
pip install -e "/absolute/path/to/microstructure-alignment/plotting_core[notebook]"
```

### 2) Install from a cloned repo path

```bash
git clone <your-repo-url> microstructure-alignment
pip install -e microstructure-alignment/plotting_core
```

## Use In Another Project

```python
import matplotlib.pyplot as plt
import numpy as np

from plotting_core import PlotNavigationController

x = np.linspace(0, 10, 1000)
y = np.sin(x)

fig, ax = plt.subplots()
ax.plot(x, y)

nav = PlotNavigationController(fig, [ax])
nav.refresh_home_limits(ax)

def on_press(event):
    nav.on_key_press(event)
    nav.start_drag(event)

def on_motion(event):
    nav.handle_motion(event)

def on_release(event):
    nav.finish_drag(event)

def on_scroll(event):
    nav.handle_scroll(event)

def on_key_release(event):
    nav.on_key_release(event)
    if str(getattr(event, "key", "")).lower() == "r":
        nav.reset_zoom(ax)

fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("motion_notify_event", on_motion)
fig.canvas.mpl_connect("button_release_event", on_release)
fig.canvas.mpl_connect("scroll_event", on_scroll)
fig.canvas.mpl_connect("key_release_event", on_key_release)

plt.show()
```

## Example Notebooks

- `notebooks/01_basic_navigation.ipynb`
- `notebooks/02_nearest_point_pick.ipynb`
- `notebooks/03_multi_axes_navigation.ipynb`

Run from the package directory:

```bash
cd /absolute/path/to/microstructure-alignment/plotting_core
jupyter lab
```
