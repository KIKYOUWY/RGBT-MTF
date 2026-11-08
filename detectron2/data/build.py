import itertools
import operator
import torch
import torch.utils.data as torchdata
from detectron2.utils.comm import get_world_size
from detectron2.utils.env import seed_all_rng
from .catalog import DatasetCatalog
from .common import AspectRatioGroupedDataset, DatasetFromList, MapDataset, ToIterableDataset
from .samplers import TrainingSampler, InferenceSampler

def get_detection_dataset_dicts(names, filter_empty=True):
    if isinstance(names, str):
        names = [names]
    records = list(itertools.chain.from_iterable((DatasetCatalog.get(n) for n in names)))
    if filter_empty:
        records = [r for r in records if any((not a.get('iscrowd', 0) for a in r.get('annotations', [])))]
    if not records:
        raise ValueError('The configured dataset contains no usable records.')
    return records

def build_detection_train_loader(cfg, *, mapper):
    records = get_detection_dataset_dicts(cfg.DATASETS.TRAIN, cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS)
    dataset = MapDataset(DatasetFromList(records, copy=False), mapper)
    return build_batch_data_loader(dataset, TrainingSampler(len(dataset)), cfg.SOLVER.IMS_PER_BATCH, aspect_ratio_grouping=cfg.DATALOADER.ASPECT_RATIO_GROUPING, num_workers=cfg.DATALOADER.NUM_WORKERS)

def build_detection_test_loader(cfg, dataset_name, *, mapper):
    records = get_detection_dataset_dicts(dataset_name, filter_empty=False)
    dataset = MapDataset(DatasetFromList(records, copy=False), mapper)
    return torchdata.DataLoader(dataset, batch_size=1, sampler=InferenceSampler(len(dataset)), num_workers=cfg.DATALOADER.NUM_WORKERS, collate_fn=trivial_batch_collator)

def build_batch_data_loader(dataset, sampler, total_batch_size, *, aspect_ratio_grouping=False, num_workers=0, collate_fn=None, drop_last: bool=True, **kwargs):

    world_size = get_world_size()
    assert total_batch_size > 0 and total_batch_size % world_size == 0, 'Total batch size ({}) must be divisible by the number of gpus ({}).'.format(total_batch_size, world_size)
    batch_size = total_batch_size // world_size
    if isinstance(dataset, torchdata.IterableDataset):
        assert sampler is None, 'sampler must be None if dataset is IterableDataset'
    else:
        dataset = ToIterableDataset(dataset, sampler, shard_chunk_size=batch_size)
    if aspect_ratio_grouping:
        assert drop_last, 'Aspect ratio grouping will drop incomplete batches.'
        data_loader = torchdata.DataLoader(dataset, num_workers=num_workers, collate_fn=operator.itemgetter(0), worker_init_fn=worker_init_reset_seed, **kwargs)
        data_loader = AspectRatioGroupedDataset(data_loader, batch_size)
        if collate_fn is None:
            return data_loader
        return MapDataset(data_loader, collate_fn)
    else:
        return torchdata.DataLoader(dataset, shuffle=False, batch_size=batch_size, drop_last=drop_last, num_workers=num_workers, collate_fn=trivial_batch_collator if collate_fn is None else collate_fn, worker_init_fn=worker_init_reset_seed, **kwargs)

def trivial_batch_collator(batch):

    return batch

def worker_init_reset_seed(worker_id):
    initial_seed = torch.initial_seed() % 2 ** 31
    seed_all_rng(initial_seed + worker_id)
