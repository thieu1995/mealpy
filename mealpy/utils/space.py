#!/usr/bin/env python
# Created by "Thieu" at 05:33, 28/09/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import numbers as nb
from abc import ABC, abstractmethod
from mealpy.utils import transfer


class LabelEncoder:
    """
    Encode categorical features as integer labels.
    Especially, it can encode a list of mixed types including integer, float, and string.
    Better than scikit-learn module for mixed-type arrays.
    """

    def __init__(self):
        self.unique_labels = None
        self.label_to_index = {}

    def set_y(self, y):
        if isinstance(y, np.ndarray) and y.ndim == 0:
            return (y.item(),)
        if not isinstance(y, (list, tuple, np.ndarray)):
            y = (y,)
        return y

    @staticmethod
    def _label_key(value):
        # NumPy scalars should match their Python equivalents, but False, 0 and 0.0
        # must remain distinct even though Python considers them equal.
        if isinstance(value, np.generic):
            value = value.item()
        return type(value), value

    def fit(self, y):
        """
        Fit label encoder to a given set of labels.

        Parameters
        ----------
        y : list, tuple
            Labels to encode.
        """
        def safe_key(val):
            # Convert None -> 0, numbers -> 1, strings -> 2, other objects -> 3
            if val is None:
                return (0, '')
            elif isinstance(val, nb.Number):
                return (1, val)
            elif isinstance(val, str):
                return (2, val)
            else:
                return (3, str(val))

        # Retain input order for seeded sampling and sorted order for encoding.
        labels = {}
        for label in y:
            labels.setdefault(self._label_key(label), label)
        self.classes_in_order = tuple(labels.values())
        self.unique_labels = sorted(self.classes_in_order, key=safe_key)
        self.label_to_index = {self._label_key(label): i for i, label in enumerate(self.unique_labels)}
        return self

    def transform(self, y):
        """
        Transform labels to encoded integer labels.

        Parameters
        ----------
        y : list, tuple
            Labels to encode.

        Returns
        -------
        encoded_labels : list
            Encoded integer labels.
        """
        if self.unique_labels is None:
            raise ValueError("Label encoder has not been fit yet.")
        y = self.set_y(y)
        return [self.label_to_index[self._label_key(label)] for label in y]

    def fit_transform(self, y):
        """Fit label encoder and return encoded labels.

        Parameters
        ----------
        y : list, tuple
            Target values.

        Returns
        -------
        y : list
            Encoded labels.
        """
        return self.fit(y).transform(y)

    def inverse_transform(self, y):
        """
        Transform integer labels to original labels.

        Parameters
        ----------
        y : list, tuple
            Encoded integer labels.

        Returns
        -------
        original_labels : list
            Original labels.
        """
        if self.unique_labels is None:
            raise ValueError("Label encoder has not been fit yet.")
        y = self.set_y(y)
        result = []
        for i in y:
            if isinstance(i, nb.Real) and 0 <= i < len(self.unique_labels) and i == int(i):
                result.append(self.unique_labels[int(i)])
            else:
                result.append("unknown")
        return result


class BaseVar(ABC):
    SUPPORTED_ARRAY = [tuple, list, np.ndarray]

    def __init__(self, name="variable"):
        self.name = name
        self.n_vars = None
        self.lb, self.ub = None, None
        self._seed = None
        self.generator = np.random.default_rng()

    def set_n_vars(self, n_vars):
        if type(n_vars) is int and n_vars > 0:
            self.n_vars = n_vars
        else:
            raise ValueError(f"Invalid n_vars. It should be integer and > 0.")

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, value: int) -> None:
        self._seed = value
        self.generator = np.random.default_rng(self._seed)

    @abstractmethod
    def encode(self, x):
        pass

    @abstractmethod
    def decode(self, x):
        pass

    @abstractmethod
    def correct(self, x):
        pass

    @abstractmethod
    def generate(self):
        pass

    @staticmethod
    def round(x):
        frac = x - np.floor(x)
        t1 = np.floor(x)
        t2 = np.ceil(x)
        return np.where(frac < 0.5, t1, t2)


def _check_numeric_bounds(lb, ub):
    if lb.size == 0:
        raise ValueError("Invalid lb or ub. Bounds cannot be empty.")
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError("Invalid lb or ub. Bounds must be finite.")
    if np.any(lb > ub):
        raise ValueError("Invalid lb or ub. Each lower bound must not exceed its upper bound.")


class FloatVar(BaseVar):
    def __init__(self, lb=-10., ub=10., name="float"):
        super().__init__(name)
        self._set_bounds(lb, ub)

    def _set_bounds(self, lb, ub):
        if isinstance(lb, nb.Number) and isinstance(ub, nb.Number):
            self.lb, self.ub = np.array((lb, ), dtype=float), np.array((ub,), dtype=float)
            self.n_vars = 1
        elif type(lb) in self.SUPPORTED_ARRAY and type(ub) in self.SUPPORTED_ARRAY:
            if len(lb) == len(ub):
                self.lb, self.ub = np.array(lb, dtype=float), np.array(ub, dtype=float)
                self.n_vars = len(lb)
            else:
                raise ValueError(f"Invalid lb or ub. Length of lb should equal to length of ub.")
        else:
            raise TypeError(f"Invalid lb or ub. It should be one of following: {self.SUPPORTED_ARRAY}")
        _check_numeric_bounds(self.lb, self.ub)

    def encode(self, x):
        return np.array(x, dtype=float)

    def decode(self, x):
        x = self.correct(x)
        return np.array(x, dtype=float)

    def correct(self, x):
        return np.clip(x, self.lb, self.ub)

    def generate(self):
        return self.generator.uniform(self.lb, self.ub)


class IntegerVar(BaseVar):
    def __init__(self, lb=-10, ub=10, name="integer"):
        super().__init__(name)
        self.eps = 1e-4
        self._set_bounds(lb, ub)

    def _set_bounds(self, lb, ub):
        if isinstance(lb, nb.Number) and isinstance(ub, nb.Number):
            lb, ub = np.array((np.trunc(lb),), dtype=float), np.array((np.trunc(ub),), dtype=float)
        elif type(lb) in self.SUPPORTED_ARRAY and type(ub) in self.SUPPORTED_ARRAY:
            if len(lb) == len(ub):
                lb, ub = np.array(lb, dtype=float), np.array(ub, dtype=float)
            else:
                raise ValueError(f"Invalid lb or ub. Length of lb should equal to length of ub.")
        else:
            raise TypeError(f"Invalid lb or ub. It should be one of following: {self.SUPPORTED_ARRAY}")
        _check_numeric_bounds(lb, ub)
        self.lb, self.ub = lb - 0.5, ub + (0.5 - self.eps)
        self.n_vars = len(lb)

    def encode(self, x):
        return np.array(x, dtype=float)

    def decode(self, x):
        x = self.correct(x)
        x = self.round(x)
        return np.array(x, dtype=int)

    def correct(self, x):
        return np.clip(x, self.lb, self.ub)

    def generate(self):
        return self.generator.integers(self.lb+0.5, self.ub+0.5+self.eps)


class StringVar(BaseVar):
    def __init__(self, valid_sets=(("",),), name="string"):
        super().__init__(name)
        self.eps = 1e-4
        self._set_bounds(valid_sets)

    def _set_bounds(self, valid_sets):
        if type(valid_sets) not in self.SUPPORTED_ARRAY:
            raise TypeError(f"Invalid valid_sets. It should be {self.SUPPORTED_ARRAY}.")
        if len(valid_sets) == 0:
            raise ValueError("valid_sets cannot be empty.")
        if type(valid_sets[0]) not in self.SUPPORTED_ARRAY:
            valid_sets = (valid_sets,)
        elif any(len(group) < 2 for group in valid_sets):
            raise ValueError("Invalid valid_sets. All variables need to have at least 2 values.")
        self.n_vars = len(valid_sets)
        self.list_le = [LabelEncoder().fit(group) for group in valid_sets]
        self.valid_sets = tuple(le.classes_in_order for le in self.list_le)
        self.lb = np.zeros(self.n_vars)
        self.ub = np.array([len(group) - self.eps for group in self.valid_sets])

    def encode(self, x):
        if self.n_vars == 1:
            x = self.list_le[0].set_y(x)
        if len(x) != self.n_vars:
            raise ValueError(f"Expected {self.n_vars} labels, got {len(x)}.")
        return np.array([le.transform(val)[0] for (le, val) in zip(self.list_le, x)], dtype=float)

    def decode(self, x):
        x = self.correct(x)
        return [le.inverse_transform(val)[0] for (le, val) in zip(self.list_le, x)]

    def correct(self, x):
        x = np.clip(x, self.lb, self.ub)
        return np.array(x, dtype=int)

    def generate(self):
        return [group[self.generator.integers(len(group))] for group in self.valid_sets]


class CategoricalVar(StringVar):
    def __init__(self, valid_sets=(("",),), name="categorical"):
        super().__init__(valid_sets, name)


class SequenceVar(BaseVar):
    def __init__(self, valid_sets, return_type=tuple, name="sequence"):
        super().__init__(name)
        self.eps = 1e-4
        self.return_type = return_type
        self._key = frozenset if return_type is set else tuple
        self.valid_sets = list(dict.fromkeys(self._key(v) for v in valid_sets))
        if not self.valid_sets:
            raise ValueError("valid_sets cannot be empty.")
        self.label_to_index = {val: i for i, val in enumerate(self.valid_sets)}
        self.index_to_label = dict(enumerate(self.valid_sets))
        self.n_vars = 1
        self.lb = np.array([0., ])
        self.ub = np.array([len(self.valid_sets) - self.eps, ])

    def encode(self, x):
        key = self._key(x)
        if key not in self.label_to_index:
            raise ValueError(f"Unknown sequence for encoding: {x}")
        return np.array([self.label_to_index[key]], dtype=float)

    def decode(self, x):
        x = self.correct(x)
        val = self.index_to_label[x[0]]
        return [self.return_type(val)]

    def correct(self, x):
        x = np.clip(x, self.lb, self.ub)
        return np.array(x, dtype=int)

    def generate(self):
        idx = self.generator.integers(0, len(self.valid_sets))
        return self.return_type(self.valid_sets[idx])


class PermutationVar(BaseVar):
    def __init__(self, valid_set=(1, 2), name="permutation"):
        super().__init__(name)
        self.eps = 1e-4
        self._set_bounds(valid_set)

    def _set_bounds(self, valid_set):
        if type(valid_set) in self.SUPPORTED_ARRAY and len(valid_set) > 1:
            self.n_vars = len(valid_set)
            self.le = LabelEncoder().fit(valid_set)
            if len(self.le.unique_labels) != self.n_vars:
                raise ValueError("PermutationVar requires unique labels in valid_set.")
            # Avoid NumPy coercing mixed labels to a common string or numeric type.
            mixed = len({type(label) for label in valid_set}) > 1
            self.valid_set = np.array(valid_set, dtype=object if mixed else None)
            self.lb = np.zeros(self.n_vars)
            self.ub = (self.n_vars - self.eps) * np.ones(self.n_vars)
        else:
            raise TypeError(f"Invalid valid_set. It should be {self.SUPPORTED_ARRAY} and contains at least 2 variables")

    def encode(self, x):
        return np.array(self.le.transform(x), dtype=float)

    def decode(self, x):
        x = self.correct(x)
        return self.le.inverse_transform(x)

    def correct(self, x):
        x = np.asarray(x)
        order = np.argsort(x, kind="stable")
        # An encoded permutation already specifies the order. Sorting it again
        # would replace it with its inverse.
        if np.array_equal(x[order], np.arange(self.n_vars)):
            return x.astype(int)
        return order

    def generate(self):
        return self.generator.permutation(self.valid_set)


class BinaryVar(BaseVar):
    def __init__(self, n_vars=1, name="binary"):
        super().__init__(name)
        self.set_n_vars(n_vars)
        self.eps = 1e-4
        self.lb = np.zeros(self.n_vars)
        self.ub = (2 - self.eps) * np.ones(self.n_vars)

    def encode(self, x):
        return np.array(x, dtype=float)

    def decode(self, x):
        x = self.correct(x)
        return np.array(x, dtype=int)

    def correct(self, x):
        return np.clip(x, self.lb, self.ub)

    def generate(self):
        return self.generator.integers(0, 2, self.n_vars)


def _decode_transfer_mask(x, dtype):
    """Read an encoded mask without drawing a second sample from the transfer function."""
    mask = np.asarray(x)
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected a mask of zeros and ones. Call correct() or Problem.correct_solution() on continuous positions first.")
    return mask.astype(dtype)


class TransferBinaryVar(BinaryVar):

    SUPPORTED_TF_FUNCS = ["vstf_01", "vstf_02", "vstf_03", "vstf_04", "sstf_01", "sstf_02", "sstf_03", "sstf_04"]

    def __init__(self, n_vars=1, name="tf-binary", tf_func="vstf_01", lb=-8., ub=8., all_zeros=True):
        super().__init__(n_vars, name)
        if tf_func in self.SUPPORTED_TF_FUNCS:
            self.tf_name = tf_func
            self.tf_func = getattr(transfer, tf_func)
        else:
            raise ValueError(f"Invalid transfer function! The supported TF funcs are: {self.SUPPORTED_TF_FUNCS}")
        self.lb = lb * np.ones(self.n_vars)
        self.ub = ub * np.ones(self.n_vars)
        self.all_zeros = all_zeros

    def decode(self, x):
        """Return the sampled mask as integers. Use correct() first for continuous positions."""
        return _decode_transfer_mask(x, int)

    def _get_correct_x(self, x):
        if self.all_zeros:
            return x
        else:
            if np.sum(x) == 0:
                x[self.generator.integers(0, len(x))] = 1
            return x

    def correct(self, x):
        x = np.clip(x, self.lb, self.ub)
        x = self.tf_func(x)
        cons = self.generator.random(len(x))
        x = np.where(cons < x, 1, 0)
        return self._get_correct_x(x)

    def generate(self):
        x = self.generator.integers(0, 2, self.n_vars)
        return self._get_correct_x(x)


class BoolVar(BaseVar):
    def __init__(self, n_vars=1, name="boolean"):
        super().__init__(name)
        self.set_n_vars(n_vars)
        self.eps = 1e-4
        self.lb = np.zeros(self.n_vars)
        self.ub = (2 - self.eps) * np.ones(self.n_vars)

    def encode(self, x):
        return np.array(x, dtype=float)

    def decode(self, x):
        x = self.correct(x)
        x = np.array(x, dtype=int)
        return x == 1

    def correct(self, x):
        return np.clip(x, self.lb, self.ub)

    def generate(self):
        return self.generator.choice([True, False], self.n_vars, replace=True)


class TransferBoolVar(BoolVar):

    SUPPORTED_TF_FUNCS = ["vstf_01", "vstf_02", "vstf_03", "vstf_04", "sstf_01", "sstf_02", "sstf_03", "sstf_04"]

    def __init__(self, n_vars=1, name="boolean", tf_func="vstf_01", lb=-8., ub=8.):
        super().__init__(n_vars, name)
        if tf_func in self.SUPPORTED_TF_FUNCS:
            self.tf_name = tf_func
            self.tf_func = getattr(transfer, tf_func)
        else:
            raise ValueError(f"Invalid transfer function! The supported TF funcs are: {self.SUPPORTED_TF_FUNCS}")
        self.lb = lb * np.ones(self.n_vars)
        self.ub = ub * np.ones(self.n_vars)

    def decode(self, x):
        """Return the sampled mask as booleans. Use correct() first for continuous positions."""
        return _decode_transfer_mask(x, bool)

    def correct(self, x):
        x = np.clip(x, self.lb, self.ub)
        x = self.tf_func(x)
        cons = self.generator.random(len(x))
        return np.where(cons < x, 1, 0)
