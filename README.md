# Take-home test: pick and place

The task and the rules are in the document you received (part 2). This is the kit that goes with it.

```
env/            the simulated cell, cameras included (do not modify)
scenes/         ten example scenes of each level
requirements.txt
```

Write `solution.py` next to this file, with a function `run(sim)`:

```python
from env import Sim, load_scenes
import solution

sim = Sim(load_scenes(1)[0])      # the first scene of level 1
solution.run(sim)
```

The images are rendered off screen through EGL, as in the check of part 1. To open a MuJoCo window in the same program,
start it with `MUJOCO_GL=glfw`.

AI tools: you may use any of them, as much as you like.

The arm's model comes from MuJoCo Menagerie (`env/assets/agilex_piper`, MIT licence, with a single visual mesh per
link). The dynamics and the depth noise are those of this test, not of the real products.
