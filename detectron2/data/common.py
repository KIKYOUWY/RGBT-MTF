import contextlib
import copy
import itertools
import logging
import numpy as np
import pickle
import random
from typing import Callable, Union
import torch
import torch.utils.data as data
from torch.utils.data.sampler import Sampler
from detectron2.utils.serialize import PicklableWrapper
__all__ = ['MapDataset', 'DatasetFromList', 'AspectRatioGroupedDataset', 'ToIterableDataset']
logger = logging.getLogger(__name__)

def _roundrobin(*iterables):

    num_active = len(iterables)
    nexts = itertools.cycle((iter(it).__next__ for it in iterables))
    while num_active:
        try:
            for next in nexts:
                yield next()
        except StopIteration:
            num_active -= 1
            nexts = itertools.cycle(itertools.islice(nexts, num_active))

def _shard_iterator_dataloader_worker(iterable, chunk_size=1):
    worker_info = data.get_worker_info()
    if worker_info is None or worker_info.num_workers == 1:
        yield from iterable
    else:
        yield from _roundrobin(*[itertools.islice(iterable, worker_info.id * chunk_size + chunk_i, None, worker_info.num_workers * chunk_size) for chunk_i in range(chunk_size)])

class _MapIterableDataset(data.IterableDataset):


    def __init__(self, dataset, map_func):
        self._dataset = dataset
        self._map_func = PicklableWrapper(map_func)

    def __len__(self):
        return len(self._dataset)

    def __iter__(self):
        for x in map(self._map_func, self._dataset):
            if x is not None:
                yield x

class MapDataset(data.Dataset):


    def __init__(self, dataset, map_func):

        self._dataset = dataset
        self._map_func = PicklableWrapper(map_func)
        self._rng = random.Random(42)
        self._fallback_candidates = set(range(len(dataset)))

    def __new__(cls, dataset, map_func):
        is_iterable = isinstance(dataset, data.IterableDataset)
        if is_iterable:
            return _MapIterableDataset(dataset, map_func)
        else:
            return super().__new__(cls)

    def __getnewargs__(self):
        return (self._dataset, self._map_func)

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        retry_count = 0
        cur_idx = int(idx)
        while True:
            data = self._map_func(self._dataset[cur_idx])
            if data is not None:
                self._fallback_candidates.add(cur_idx)
                return data
            retry_count += 1
            self._fallback_candidates.discard(cur_idx)
            cur_idx = self._rng.sample(self._fallback_candidates, k=1)[0]
            if retry_count >= 3:
                logger = logging.getLogger(__name__)
                logger.warning('Failed to apply `_map_func` for idx: {}, retry count: {}'.format(idx, retry_count))

class _TorchSerializedList:


    def __init__(self, lst: list):
        self._lst = lst

        def _serialize(data):
            buffer = pickle.dumps(data, protocol=-1)
            return np.frombuffer(buffer, dtype=np.uint8)
        logger.info('Serializing {} elements to byte tensors and concatenating them all ...'.format(len(self._lst)))
        self._lst = [_serialize(x) for x in self._lst]
        self._addr = np.asarray([len(x) for x in self._lst], dtype=np.int64)
        self._addr = torch.from_numpy(np.cumsum(self._addr))
        self._lst = torch.from_numpy(np.concatenate(self._lst))
        logger.info('Serialized dataset takes {:.2f} MiB'.format(len(self._lst) / 1024 ** 2))

    def __len__(self):
        return len(self._addr)

    def __getitem__(self, idx):
        start_addr = 0 if idx == 0 else self._addr[idx - 1].item()
        end_addr = self._addr[idx].item()
        bytes = memoryview(self._lst[start_addr:end_addr].numpy())
        return pickle.loads(bytes)
_DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = _TorchSerializedList

@contextlib.contextmanager
def set_default_dataset_from_list_serialize_method(new):

    global _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
    orig = _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
    _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = new
    yield
    _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = orig

class DatasetFromList(data.Dataset):


    def __init__(self, lst: list, copy: bool=True, serialize: Union[bool, Callable]=True):

        self._lst = lst
        self._copy = copy
        if not isinstance(serialize, (bool, Callable)):
            raise TypeError(f'Unsupported type for argument `serailzie`: {serialize}')
        self._serialize = serialize is not False
        if self._serialize:
            serialize_method = serialize if isinstance(serialize, Callable) else _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
            logger.info(f'Serializing the dataset using: {serialize_method}')
            self._lst = serialize_method(self._lst)

    def __len__(self):
        return len(self._lst)

    def __getitem__(self, idx):
        if self._copy and (not self._serialize):
            return copy.deepcopy(self._lst[idx])
        else:
            return self._lst[idx]

class ToIterableDataset(data.IterableDataset):


    def __init__(self, dataset: data.Dataset, sampler: Sampler, shard_sampler: bool=True, shard_chunk_size: int=1):

        assert not isinstance(dataset, data.IterableDataset), dataset
        assert isinstance(sampler, Sampler), sampler
        self.dataset = dataset
        self.sampler = sampler
        self.shard_sampler = shard_sampler
        self.shard_chunk_size = shard_chunk_size

    def __iter__(self):
        if not self.shard_sampler:
            sampler = self.sampler
        else:
            sampler = _shard_iterator_dataloader_worker(self.sampler, self.shard_chunk_size)
        for idx in sampler:
            yield self.dataset[idx]

    def __len__(self):
        return len(self.sampler)

class AspectRatioGroupedDataset(data.IterableDataset):


    def __init__(self, dataset, batch_size):

        self.dataset = dataset
        self.batch_size = batch_size
        self._buckets = [[] for _ in range(2)]

    def __iter__(self):
        for d in self.dataset:
            w, h = (d['width'], d['height'])
            bucket_id = 0 if w > h else 1
            bucket = self._buckets[bucket_id]
            bucket.append(d)
            if len(bucket) == self.batch_size:
                data = bucket[:]
                del bucket[:]
                yield data
