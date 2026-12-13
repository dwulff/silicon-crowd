"""Extended Data Figure 4. Quantiles of prompt biases against the normal."""

from silicon_crowd.plotting import bias_grid
from silicon_crowd.results import table


def main():
    bias_grid(table("bias_quantiles"), "quantiles", "extended_data_figure_4")


if __name__ == "__main__":
    main()
