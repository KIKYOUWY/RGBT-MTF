import copy
import logging
import types
from collections import UserDict
from typing import List
from detectron2.utils.logger import log_first_n
__all__ = ['DatasetCatalog', 'MetadataCatalog', 'Metadata']

class _DatasetCatalog(UserDict):


    def register(self, name, func):

        assert callable(func), 'You must register a function with `DatasetCatalog.register`!'
        assert name not in self, "Dataset '{}' is already registered!".format(name)
        self[name] = func

    def get(self, name):

        try:
            f = self[name]
        except KeyError as e:
            raise KeyError("Dataset '{}' is not registered! Available datasets are: {}".format(name, ', '.join(list(self.keys())))) from e
        return f()

    def list(self) -> List[str]:

        return list(self.keys())

    def remove(self, name):

        self.pop(name)

    def __str__(self):
        return 'DatasetCatalog(registered datasets: {})'.format(', '.join(self.keys()))
    __repr__ = __str__
DatasetCatalog = _DatasetCatalog()

class Metadata(types.SimpleNamespace):

    name: str = 'N/A'
    _RENAMED = {'class_names': 'thing_classes', 'dataset_id_to_contiguous_id': 'thing_dataset_id_to_contiguous_id', 'stuff_class_names': 'stuff_classes'}

    def __getattr__(self, key):
        if key in self._RENAMED:
            log_first_n(logging.WARNING, "Metadata '{}' was renamed to '{}'!".format(key, self._RENAMED[key]), n=10)
            return getattr(self, self._RENAMED[key])
        if len(self.__dict__) > 1:
            raise AttributeError("Attribute '{}' does not exist in the metadata of dataset '{}'. Available keys are {}.".format(key, self.name, str(self.__dict__.keys())))
        else:
            raise AttributeError(f"Attribute '{key}' does not exist in the metadata of dataset '{self.name}': metadata is empty.")

    def __setattr__(self, key, val):
        if key in self._RENAMED:
            log_first_n(logging.WARNING, "Metadata '{}' was renamed to '{}'!".format(key, self._RENAMED[key]), n=10)
            setattr(self, self._RENAMED[key], val)
        try:
            oldval = getattr(self, key)
            assert oldval == val, "Attribute '{}' in the metadata of '{}' cannot be set to a different value!\n{} != {}".format(key, self.name, oldval, val)
        except AttributeError:
            super().__setattr__(key, val)

    def as_dict(self):

        return copy.copy(self.__dict__)

    def set(self, **kwargs):

        for k, v in kwargs.items():
            setattr(self, k, v)
        return self

    def get(self, key, default=None):

        try:
            return getattr(self, key)
        except AttributeError:
            return default

class _MetadataCatalog(UserDict):


    def get(self, name):

        assert len(name)
        r = super().get(name, None)
        if r is None:
            r = self[name] = Metadata(name=name)
        return r

    def list(self):

        return list(self.keys())

    def remove(self, name):

        self.pop(name)

    def __str__(self):
        return 'MetadataCatalog(registered metadata: {})'.format(', '.join(self.keys()))
    __repr__ = __str__
MetadataCatalog = _MetadataCatalog()
