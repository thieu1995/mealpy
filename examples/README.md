# MEALPY examples

These examples demonstrate the current MEALPY API. For contributor tests, see the [developer test guide](../tests/README.md). Historical API examples and videos are in [EXAMPLES.md](EXAMPLES.md).

Install the checkout and run from the repository root.

```bash
python -m pip install -e .
python examples/run_simple_function.py
```

| Goal | Start here |
| --- | --- |
| Explore all 94 optimizers added in 3.2.0 | [Class names, runnable examples and references](../README.md#new-in-320) |
| Try numerical, surrogate and multitask methods | [Problem interfaces and examples](../docs/source/pages/general/optimizers_320.rst) |
| Find optimizer classes | [Optimizer lookup](run_optimizer_lookup.py) and [parameter presets](run_all_parameters.py) |
| Optimize continuous variables | [Examples by algorithm](../docs/source/pages/general/continuous_optimizers.rst) |
| Try the CEC 2020 optimizers | [Competition rankings and five examples](../docs/source/pages/general/cec2020.rst) and [F1 and RC17](run_cec2020.py) |
| Define a custom optimizer | [Optimizer subclass](build_new_optimizer.py) |
| Tune parameters or run multiple tasks | [Tuner](run_tuner.py) and [Multitask](run_multitask.py) |
| Solve discrete optimization problems | [Traveling salesman](applications/discrete-problems/traveling_salesman_problem.py), [job shop](applications/discrete-problems/job_shop_scheduling.py), and [maintenance scheduling](applications/discrete-problems/maintenance_scheduling.py) |
| Explore variable types or export charts | [Variables and history](utils/), [all charts](utils/visualize/all_charts.py) |
| Apply optimization to machine learning | [Feature selection](applications/sklearn/feature_selection.py), [SVM tuning](applications/sklearn/svm_hyperparameter_optimization.py), [Keras forecasting](applications/keras/mha-hyper-parameter-mlp-time-series.py), and [PyTorch regression](applications/pytorch/linear_regression.py) |

The lookup example lists 400 active optimizer classes. The registry also retains the deprecated `L_SHADE` name for compatibility. For new projects, use `SHADE.OriginalL_SHADE`.

Run `python examples/run_all_parameters.py --list` to see the available presets. Pass a class name to run a single preset.

Benchmark scripts that import `opfunu` require `python -m pip install opfunu`. The scikit-learn examples require `scikit-learn`. For the Keras and PyTorch examples, install the packages below and use the PyTorch backend for Keras.

```bash
python -m pip install keras torch statsmodels scikit-learn
KERAS_BACKEND=torch python examples/applications/keras/mha-hyper-parameter-mlp-time-series.py
```

Chart examples write PNG and PDF files under the working directory. Benchmark and tuning examples that export tables write to local results directories such as `history/`.

When adding or updating an example, explain the problem and its assumptions in the script or notebook. Describe what a candidate represents, what the objective measures, and how the code enforces the constraints. Keep that explanation close to the code it refers to.
