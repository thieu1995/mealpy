#!/usr/bin/env python
# Created by "Thieu" at 14:57, 12/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import logging
import os


class Logger:

    def __init__(self, log_to="console", **kwargs):
        self.log_to = log_to
        self.log_file = None
        self.__set_keyword_arguments(kwargs)
        self.default_formatter = logging.Formatter('%(asctime)s, %(levelname)s, %(name)s: %(message)s', datefmt="%Y/%m/%d %I:%M:%S %p")
        self.default_logfile = "mealpy.log"

    def __set_keyword_arguments(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def create_logger(self, name=__name__, format_str=None, separate_destination=False):
        destination = None
        if self.log_to == "file":
            destination = os.path.abspath(self.default_logfile if self.log_file is None else self.log_file)
        if separate_destination:
            name = f"{name}[{self.log_to!r}, {destination!r}]"
        logger = logging.getLogger(name)
        if separate_destination:
            logger.propagate = False
            if logger.handlers:
                return logger
        else:
            # All runs share this logger, so remove our handler if an earlier run used another destination.
            for handler in logger.handlers[:]:
                if getattr(handler, "mealpy_destination", None) not in (None, (self.log_to, destination)):
                    logger.removeHandler(handler)
                    handler.close()
        if self.log_to == "console":
            logger.setLevel(logging.INFO)
            if format_str is None:
                formatter = logging.Formatter('%(asctime)s, %(levelname)s, %(name)s: %(message)s', datefmt="%Y/%m/%d %I:%M:%S %p")
            else:
                formatter = logging.Formatter(format_str, datefmt="%Y/%m/%d %I:%M:%S %p")
            handler = logging.StreamHandler()
            handler.setFormatter(formatter)
        elif self.log_to == "file":
            logger.setLevel(logging.DEBUG)
            if format_str is None:
                formatter = logging.Formatter('%(asctime)s, %(levelname)s, %(name)s: %(message)s', datefmt="%Y/%m/%d %I:%M:%S %p")
            else:
                formatter = logging.Formatter(format_str, datefmt="%Y/%m/%d %I:%M:%S %p")
            if self.log_file is None:
                self.log_file = self.default_logfile
            handler = logging.FileHandler(self.log_file)
            handler.setFormatter(formatter)
        else:
            logger.setLevel(logging.ERROR)
            if format_str is None:
                formatter = logging.Formatter('%(asctime)s, %(levelname)s, %(name)s [line: %(lineno)d]: %(message)s', datefmt="%Y/%m/%d %I:%M:%S %p")
            else:
                formatter = logging.Formatter(format_str, datefmt="%Y/%m/%d %I:%M:%S %p")
            handler = logging.StreamHandler()
            handler.setFormatter(formatter)
        has_own_handler = any(hasattr(h, "mealpy_destination") for h in logger.handlers)
        # A requested log file is written even if the application has configured its own logging.
        if not logger.hasHandlers() or (self.log_to == "file" and not has_own_handler):
            handler.mealpy_destination = (self.log_to, destination)
            logger.addHandler(handler)
        else:
            handler.close()
        return logger
