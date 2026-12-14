"""Run an exact-construction demonstration, not a training benchmark."""
import numpy as np
from .core import rollout, SQRT2
from .constructions import multiplex10


def main():
    x = np.zeros((1, 14))
    x[0, :2] = (0.8, -0.6)
    w = multiplex10()
    out = rollout(x, w, 8)[0]
    print("Nonzero weights:", np.count_nonzero(w))
    print("t, fixed IO output, unnormalized difference")
    for i, value in enumerate(out, 1):
        print(f"{i}, {value:.10f}, {SQRT2 * value:.10f}")


if __name__ == "__main__":
    main()
