"""Extended Data Figure 3. Shape of prompt biases.

Density of prompt biases (each prompt's expectation minus the item mean over
120 prompts, in within-item s.d. units), pooled over items, against the
standard normal.
"""

from silicon_crowd.plotting import bias_grid
from silicon_crowd.results import table


def main():
    bias_grid(table("bias_density"), "density", "extended_data_figure_3")


if __name__ == "__main__":
    main()
