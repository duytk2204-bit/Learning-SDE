"""Recompute descriptive statistics wherever the individual runs are available."""
from statistics import mean, stdev


def aggregate(cell):
    if "values" in cell and "mean" in cell and cell.get("n"):
        xs = cell["values"]
        if len(xs) != cell["n"]:
            raise ValueError("Incorrect number of runs")
        cell.update(mean=mean(xs), std=stdev(xs) if len(xs)>1 else 0.,
                    min=min(xs), max=max(xs))
    return cell
