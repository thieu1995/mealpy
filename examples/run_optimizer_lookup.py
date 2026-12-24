"""List available optimizers and look one up by class name.

Use the class name to look up one implementation, such as OriginalPSO.
Use the module name, such as PSO, to discover the variants in that family.
The lookup returns classes, which you can instantiate with parameters
before calling solve.
"""

from mealpy import get_all_optimizers, get_optimizer_by_class, get_optimizer_by_name


def main():
    optimizers = get_all_optimizers(verbose=False)
    print(f"Found {len(optimizers)} optimizer classes.")
    for name in ("BaseGA", "OriginalPSO"):
        optimizer = get_optimizer_by_class(name)
        print(f"{name} = {optimizer.__module__}.{optimizer.__name__}")
    print(f"PSO variants = {', '.join(sorted(set(get_optimizer_by_name('PSO')) & optimizers.keys()))}")


if __name__ == "__main__":
    main()
