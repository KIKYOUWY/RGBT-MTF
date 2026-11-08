import os
import itertools
from typing import Any, Dict, List, Set
import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import build_detection_train_loader, build_detection_test_loader
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch, hooks
from detectron2.evaluation import COCOEvaluator, verify_results
from detectron2.solver.build import maybe_add_gradient_clipping
from diffusiondet import add_vid_amtf_config
from diffusiondet.data import add_paired_data_config, register_paired_datasets, PairedDatasetMapper
DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), 'configs', 'vid_amtf.res50.yaml')

class Trainer(DefaultTrainer):

    def build_hooks(self):
        configured = super().build_hooks()
        if self.cfg.SOLVER.CHECKPOINT_PERIOD <= 0:
            configured = [h for h in configured if not isinstance(h, hooks.PeriodicCheckpointer)]
        return configured

    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(cfg, mapper=PairedDatasetMapper(cfg, True))

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        return build_detection_test_loader(cfg, dataset_name, mapper=PairedDatasetMapper(cfg, False))

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        output_folder = output_folder or os.path.join(cfg.OUTPUT_DIR, 'inference')
        if cfg.MODEL.VID_AMTF.BOX_TYPE == 'obb':
            from diffusiondet.rotated_evaluation import RotatedEvaluator
            return RotatedEvaluator(dataset_name, distributed=True, output_dir=output_folder)
        return COCOEvaluator(dataset_name, distributed=True, output_dir=output_folder, use_fast_impl=False)

    @classmethod
    def build_optimizer(cls, cfg, model):
        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for key, value in model.named_parameters(recurse=True):
            if not value.requires_grad:
                continue
            if value in memo:
                continue
            memo.add(value)
            lr = cfg.SOLVER.BASE_LR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY
            if 'backbone' in key:
                lr = lr * cfg.SOLVER.BACKBONE_MULTIPLIER
            params += [{'params': [value], 'lr': lr, 'weight_decay': weight_decay}]

        def maybe_add_full_model_gradient_clipping(optim):
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = cfg.SOLVER.CLIP_GRADIENTS.ENABLED and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == 'full_model' and (clip_norm_val > 0.0)

            class FullModelGradientClippingOptimizer(optim):

                def step(self, closure=None):
                    all_params = itertools.chain(*[x['params'] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)
            return FullModelGradientClippingOptimizer if enable else optim
        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == 'ADAMW':
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(params, cfg.SOLVER.BASE_LR)
        else:
            raise NotImplementedError(f'no optimizer type {optimizer_type}')
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == 'full_model':
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

def setup(args):
    cfg = get_cfg()
    add_vid_amtf_config(cfg)
    add_paired_data_config(cfg)
    cfg.merge_from_file(args.config_file or DEFAULT_CONFIG)
    cfg.merge_from_list(args.opts)
    if getattr(args, 'box_type', None) is not None:
        cfg.MODEL.VID_AMTF.BOX_TYPE = args.box_type
    box_type = cfg.MODEL.VID_AMTF.BOX_TYPE
    if box_type not in ('hbb', 'obb'):
        raise ValueError('MODEL.VID_AMTF.BOX_TYPE must be hbb or obb.')
    cfg.MODEL.META_ARCHITECTURE = 'VIDAMTFOBB' if box_type == 'obb' else 'VIDAMTF'
    if cfg.OUTPUT_DIR in ('output/vid_amtf', 'output/vid_amtf_obb'):
        cfg.OUTPUT_DIR = 'output/vid_amtf_obb' if box_type == 'obb' else 'output/vid_amtf'
    cfg.freeze()
    default_setup(cfg, args)
    register_paired_datasets(cfg)
    return cfg

def main(args):
    cfg = setup(args)
    if args.eval_only:
        if not cfg.MODEL.WEIGHTS:
            raise ValueError('Set MODEL.WEIGHTS to a trained checkpoint for evaluation.')
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=args.resume)
        results = Trainer.test(cfg, model)
        verify_results(cfg, results)
        return results
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()

def run_cli(eval_only=False):
    parser = default_argument_parser()
    parser.add_argument('--box-type', choices=('hbb', 'obb'), default=None)
    parser.set_defaults(config_file=DEFAULT_CONFIG, eval_only=eval_only)
    args = parser.parse_args()
    if eval_only:
        args.eval_only = True
    return launch(main, args.num_gpus, num_machines=args.num_machines, machine_rank=args.machine_rank, dist_url=args.dist_url, args=(args,))
if __name__ == '__main__':
    run_cli()
