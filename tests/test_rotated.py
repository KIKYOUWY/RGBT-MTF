import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import torch
from detectron2.data import MetadataCatalog
from detectron2.structures import Boxes, Instances
from detectron2.structures.rotated_geometry import rotated_iou, rotated_nms, resize_rboxes, rboxes_to_xyxy
from diffusiondet.rotated_detection_loss import angle_distance
from diffusiondet.rotated_evaluation import RotatedEvaluator


class RotatedChecks(unittest.TestCase):
    def test_exact_iou_and_gradient(self):
        box = torch.tensor([[0., 0., 20., 4., 0.]], dtype=torch.float64)
        perpendicular = box.clone()
        perpendicular[:, 4] = 90
        self.assertAlmostEqual(rotated_iou(box, box).item(), 1.0)
        self.assertAlmostEqual(rotated_iou(box, perpendicular).item(), 1 / 9)
        x = torch.tensor([[2., 3., 13., 5., 17.]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[4., 4., 11., 4., -11.]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: rotated_iou(a, b, aligned=True), (x, y), atol=1e-4))

    def test_nms_angles_and_classes(self):
        boxes = torch.tensor([[0., 0., 20., 4., 0.], [0., 0., 20., 4., 90.]])
        scores = torch.tensor([.9, .8])
        self.assertEqual(len(rotated_nms(boxes, scores, torch.tensor([0, 0]))), 2)
        self.assertEqual(len(rotated_nms(boxes[[0, 0]], scores, torch.tensor([0, 0]))), 1)
        self.assertEqual(len(rotated_nms(boxes[[0, 0]], scores, torch.tensor([0, 1]))), 2)
        self.assertAlmostEqual(angle_distance(torch.tensor(89.), torch.tensor(-89.)).item(), 2 / 90)

    def test_empty_and_resize(self):
        empty = torch.empty(0, 5)
        self.assertEqual(tuple(resize_rboxes(empty, 2, 2).shape), (0, 5))
        box = torch.tensor([[8., 9., 14., 3., 39.]])
        self.assertGreater(rotated_iou(box, resize_rboxes(box, 1, 1)).item(), .99999)

    def test_evaluation_uses_orientation(self):
        name = 'vid_amtf_obb_unit_test'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'annotations.json'
            path.write_text(json.dumps({
                'images': [{'id': 1, 'file_name': 'unused.jpg', 'height': 64, 'width': 64}],
                'categories': [{'id': 1, 'name': 'target'}],
                'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1,
                                 'bbox': [32, 32, 20, 4, 45], 'area': 80, 'iscrowd': 0}]}))
            MetadataCatalog.get(name).set(json_file=str(path), thing_classes=['target'],
                                          thing_dataset_id_to_contiguous_id={1: 0})
            try:
                for angle, expected in ((45., 100.), (-45., 0.), (225., 100.)):
                    evaluator = RotatedEvaluator(name, distributed=False)
                    prediction = Instances((64, 64))
                    prediction.pred_rboxes = torch.tensor([[32., 32., 20., 4., angle]])
                    prediction.pred_boxes = Boxes(rboxes_to_xyxy(prediction.pred_rboxes))
                    prediction.scores = torch.tensor([.99])
                    prediction.pred_classes = torch.tensor([0])
                    evaluator.process([{'image_id': 1}], [{'instances': prediction}])
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = evaluator.evaluate()
                    self.assertAlmostEqual(result['rbbox']['AP50'], expected)
            finally:
                MetadataCatalog.remove(name)


if __name__ == '__main__':
    unittest.main()
