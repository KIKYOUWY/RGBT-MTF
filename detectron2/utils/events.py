import datetime
import json
import logging
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Optional
import torch
from fvcore.common.history_buffer import HistoryBuffer
from detectron2.utils.file_io import PathManager
__all__ = ['get_event_storage', 'JSONWriter', 'CommonMetricPrinter', 'EventStorage']
_CURRENT_STORAGE_STACK = []

def get_event_storage():

    assert len(_CURRENT_STORAGE_STACK), "get_event_storage() has to be called inside a 'with EventStorage(...)' context!"
    return _CURRENT_STORAGE_STACK[-1]


class EventWriter:


    def write(self):
        raise NotImplementedError

    def close(self):
        pass

class JSONWriter(EventWriter):


    def __init__(self, json_file, window_size=20):

        self._file_handle = PathManager.open(json_file, 'a')
        self._window_size = window_size
        self._last_write = -1

    def write(self):
        storage = get_event_storage()
        to_save = defaultdict(dict)
        for k, (v, iter) in storage.latest_with_smoothing_hint(self._window_size).items():
            if iter <= self._last_write:
                continue
            to_save[iter][k] = v
        if len(to_save):
            all_iters = sorted(to_save.keys())
            self._last_write = max(all_iters)
        for itr, scalars_per_iter in to_save.items():
            scalars_per_iter['iteration'] = itr
            self._file_handle.write(json.dumps(scalars_per_iter, sort_keys=True) + '\n')
        self._file_handle.flush()
        try:
            os.fsync(self._file_handle.fileno())
        except AttributeError:
            pass

    def close(self):
        self._file_handle.close()


class CommonMetricPrinter(EventWriter):


    def __init__(self, max_iter: Optional[int]=None, window_size: int=20):

        self.logger = logging.getLogger('detectron2.utils.events')
        self._max_iter = max_iter
        self._window_size = window_size
        self._last_write = None

    def _get_eta(self, storage) -> Optional[str]:
        if self._max_iter is None:
            return ''
        iteration = storage.iter
        try:
            eta_seconds = storage.history('time').median(1000) * (self._max_iter - iteration - 1)
            storage.put_scalar('eta_seconds', eta_seconds, smoothing_hint=False)
            return str(datetime.timedelta(seconds=int(eta_seconds)))
        except KeyError:
            eta_string = None
            if self._last_write is not None:
                estimate_iter_time = (time.perf_counter() - self._last_write[1]) / (iteration - self._last_write[0])
                eta_seconds = estimate_iter_time * (self._max_iter - iteration - 1)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
            self._last_write = (iteration, time.perf_counter())
            return eta_string

    def write(self):
        storage = get_event_storage()
        iteration = storage.iter
        if iteration == self._max_iter:
            return
        try:
            avg_data_time = storage.history('data_time').avg(storage.count_samples('data_time', self._window_size))
            last_data_time = storage.history('data_time').latest()
        except KeyError:
            avg_data_time = None
            last_data_time = None
        try:
            avg_iter_time = storage.history('time').global_avg()
            last_iter_time = storage.history('time').latest()
        except KeyError:
            avg_iter_time = None
            last_iter_time = None
        try:
            lr = '{:.5g}'.format(storage.history('lr').latest())
        except KeyError:
            lr = 'N/A'
        eta_string = self._get_eta(storage)
        if torch.cuda.is_available():
            max_mem_mb = torch.cuda.max_memory_allocated() / 1024.0 / 1024.0
        else:
            max_mem_mb = None
        self.logger.info(str.format(' {eta}iter: {iter}  {losses}  {non_losses}  {avg_time}{last_time}' + '{avg_data_time}{last_data_time} lr: {lr}  {memory}', eta=f'eta: {eta_string}  ' if eta_string else '', iter=iteration, losses='  '.join(['{}: {:.4g}'.format(k, v.median(storage.count_samples(k, self._window_size))) for k, v in storage.histories().items() if 'loss' in k]), non_losses='  '.join(['{}: {:.4g}'.format(k, v.median(storage.count_samples(k, self._window_size))) for k, v in storage.histories().items() if '[metric]' in k]), avg_time='time: {:.4f}  '.format(avg_iter_time) if avg_iter_time is not None else '', last_time='last_time: {:.4f}  '.format(last_iter_time) if last_iter_time is not None else '', avg_data_time='data_time: {:.4f}  '.format(avg_data_time) if avg_data_time is not None else '', last_data_time='last_data_time: {:.4f}  '.format(last_data_time) if last_data_time is not None else '', lr=lr, memory='max_mem: {:.0f}M'.format(max_mem_mb) if max_mem_mb is not None else ''))

class EventStorage:


    def __init__(self, start_iter=0):

        self._history = defaultdict(HistoryBuffer)
        self._smoothing_hints = {}
        self._latest_scalars = {}
        self._iter = start_iter
        self._current_prefix = ''
        self._vis_data = []
        self._histograms = []

    def put_image(self, img_name, img_tensor):

        self._vis_data.append((img_name, img_tensor, self._iter))

    def put_scalar(self, name, value, smoothing_hint=True, cur_iter=None):

        name = self._current_prefix + name
        cur_iter = self._iter if cur_iter is None else cur_iter
        history = self._history[name]
        value = float(value)
        history.update(value, cur_iter)
        self._latest_scalars[name] = (value, cur_iter)
        existing_hint = self._smoothing_hints.get(name)
        if existing_hint is not None:
            assert existing_hint == smoothing_hint, 'Scalar {} was put with a different smoothing_hint!'.format(name)
        else:
            self._smoothing_hints[name] = smoothing_hint

    def put_scalars(self, *, smoothing_hint=True, cur_iter=None, **kwargs):

        for k, v in kwargs.items():
            self.put_scalar(k, v, smoothing_hint=smoothing_hint, cur_iter=cur_iter)

    def put_histogram(self, hist_name, hist_tensor, bins=1000):

        ht_min, ht_max = (hist_tensor.min().item(), hist_tensor.max().item())
        hist_counts = torch.histc(hist_tensor, bins=bins)
        hist_edges = torch.linspace(start=ht_min, end=ht_max, steps=bins + 1, dtype=torch.float32)
        hist_params = dict(tag=hist_name, min=ht_min, max=ht_max, num=len(hist_tensor), sum=float(hist_tensor.sum()), sum_squares=float(torch.sum(hist_tensor ** 2)), bucket_limits=hist_edges[1:].tolist(), bucket_counts=hist_counts.tolist(), global_step=self._iter)
        self._histograms.append(hist_params)

    def history(self, name):

        ret = self._history.get(name, None)
        if ret is None:
            raise KeyError('No history metric available for {}!'.format(name))
        return ret

    def histories(self):

        return self._history

    def latest(self):

        return self._latest_scalars

    def latest_with_smoothing_hint(self, window_size=20):

        result = {}
        for k, (v, itr) in self._latest_scalars.items():
            result[k] = (self._history[k].median(self.count_samples(k, window_size)) if self._smoothing_hints[k] else v, itr)
        return result

    def count_samples(self, name, window_size=20):

        samples = 0
        data = self._history[name].values()
        for _, iter_ in reversed(data):
            if iter_ > data[-1][1] - window_size:
                samples += 1
            else:
                break
        return samples

    def smoothing_hints(self):

        return self._smoothing_hints

    def step(self):

        self._iter += 1

    @property
    def iter(self):

        return self._iter

    @iter.setter
    def iter(self, val):
        self._iter = int(val)

    @property
    def iteration(self):
        return self._iter

    def __enter__(self):
        _CURRENT_STORAGE_STACK.append(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        assert _CURRENT_STORAGE_STACK[-1] == self
        _CURRENT_STORAGE_STACK.pop()

    @contextmanager
    def name_scope(self, name):

        old_prefix = self._current_prefix
        self._current_prefix = name.rstrip('/') + '/'
        yield
        self._current_prefix = old_prefix

    def clear_images(self):

        self._vis_data = []

    def clear_histograms(self):

        self._histograms = []
