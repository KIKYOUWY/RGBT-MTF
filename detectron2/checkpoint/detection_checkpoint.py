from fvcore.common.checkpoint import Checkpointer
from detectron2.utils import comm

class DetectionCheckpointer(Checkpointer):

    def __init__(self, model, save_dir='', *, save_to_disk=None, **checkpointables):
        super().__init__(model, save_dir, save_to_disk=comm.is_main_process() if save_to_disk is None else save_to_disk, **checkpointables)

    def _load_model(self, checkpoint):


        model = self.model.module if hasattr(self.model, 'module') else self.model
        expected = model.state_dict()
        for name, value in checkpoint.get('model', {}).items():
            key = name.removeprefix('module.')
            if '.bboxes_delta.' in key and key in expected and value.shape != expected[key].shape:
                raise ValueError('Checkpoint detection-head dimensions do not match --box-type. '
                                 'Use a checkpoint trained for the selected HBB/OBB mode.')
        return super()._load_model(checkpoint)
