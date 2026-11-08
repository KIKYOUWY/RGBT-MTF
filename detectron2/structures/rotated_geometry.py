import math
import torch


def wrap_angle(angle):
    return torch.remainder(angle + 90.0, 180.0) - 90.0


def canonicalize_rboxes(boxes):
    cx, cy, w, h, angle = boxes.unbind(-1)
    swap = h > w
    return torch.stack((cx, cy, torch.where(swap, h, w),
                        torch.where(swap, w, h),
                        wrap_angle(angle + swap.to(angle.dtype) * 90.0)), -1)


def xyxy_to_rboxes(boxes):
    center = (boxes[..., :2] + boxes[..., 2:]) * 0.5
    size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1e-4)
    return canonicalize_rboxes(torch.cat((center, size, size[..., :1] * 0), -1))


def rboxes_to_corners(boxes):
    angle = boxes[..., 4] * (math.pi / 180.0)
    c, s = angle.cos(), angle.sin()
    rotation = torch.stack((c, -s, s, c), -1).reshape(*angle.shape, 2, 2)
    signs = boxes.new_tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    local = boxes[..., None, 2:4] * signs * 0.5
    return torch.matmul(local, rotation.transpose(-1, -2)) + boxes[..., None, :2]


def rboxes_to_xyxy(boxes):
    corners = rboxes_to_corners(boxes)
    return torch.cat((corners.amin(-2), corners.amax(-2)), -1)


def corners_to_rboxes(corners):

    edges = corners.roll(-1, -2) - corners
    angles = torch.atan2(edges[..., 1], edges[..., 0])
    c, s = angles.cos(), angles.sin()
    rotation = torch.stack((c, s, -s, c), -1).reshape(*angles.shape, 2, 2)
    local = torch.matmul(corners.unsqueeze(-3), rotation.transpose(-1, -2))
    lo, hi = local.amin(-2), local.amax(-2)
    sizes = hi - lo
    centers = torch.matmul(((lo + hi) * 0.5).unsqueeze(-2), rotation).squeeze(-2)
    candidates = torch.cat((centers, sizes, (angles * (180.0 / math.pi)).unsqueeze(-1)), -1)
    best = sizes.prod(-1).argmin(-1)
    chosen = candidates.gather(-2, best[..., None, None].expand(*best.shape, 1, 5)).squeeze(-2)
    return canonicalize_rboxes(chosen)


def resize_rboxes(boxes, scale_x, scale_y):


    corners = rboxes_to_corners(boxes) * boxes.new_tensor([scale_x, scale_y])
    return corners_to_rboxes(corners)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _intersection_area(a, b):

    edge_a, edge_b = a.roll(-1, -2) - a, b.roll(-1, -2) - b
    eps = 1e-7
    inside_a = (_cross(edge_b[..., None, :, :], a[..., :, None, :] - b[..., None, :, :]) >= -eps).all(-1)
    inside_b = (_cross(edge_a[..., None, :, :], b[..., :, None, :] - a[..., None, :, :]) >= -eps).all(-1)
    r, s = edge_a[..., :, None, :], edge_b[..., None, :, :]
    delta = b[..., None, :, :] - a[..., :, None, :]
    denom = _cross(r, s)
    safe = torch.where(denom.abs() > eps, denom, torch.ones_like(denom))
    t, u = _cross(delta, s) / safe, _cross(delta, r) / safe
    valid_edges = (denom.abs() > eps) & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
    intersections = (a[..., :, None, :] + t[..., None] * r).flatten(-3, -2)
    shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    points = torch.cat((a.expand(*shape, 4, 2), b.expand(*shape, 4, 2), intersections), -2)
    valid = torch.cat((inside_a, inside_b, valid_edges.flatten(-2)), -1)
    count = valid.sum(-1)
    center = (points * valid[..., None]).sum(-2) / count.clamp_min(1)[..., None]
    relative = points - center[..., None, :]
    angles = torch.atan2(relative[..., 1], relative[..., 0])
    order = angles.masked_fill(~valid, 10.0).argsort(-1)
    points = points.gather(-2, order[..., None].expand(*shape, 24, 2))


    points = points - center[..., None, :]

    positions = torch.arange(23, device=points.device)
    area = (_cross(points[..., :-1, :], points[..., 1:, :]) * (positions < (count - 1)[..., None])).sum(-1)
    last = points.gather(-2, (count - 1).clamp_min(0)[..., None, None].expand(*shape, 1, 2)).squeeze(-2)
    area = (area + _cross(last, points[..., 0, :])).abs() * 0.5
    return torch.where(count >= 3, area, torch.zeros_like(area))


def rotated_iou(boxes1, boxes2, aligned=False):

    if boxes1.ndim != 2 or boxes2.ndim != 2 or boxes1.shape[-1] != 5 or boxes2.shape[-1] != 5:
        raise ValueError("Expected Nx5 and Mx5 rotated boxes.")
    if aligned and len(boxes1) != len(boxes2):
        raise ValueError("Aligned IoU requires equal box counts.")
    if len(boxes1) == 0 or len(boxes2) == 0:
        return boxes1.new_zeros((len(boxes1),) if aligned else (len(boxes1), len(boxes2)))
    a, b = rboxes_to_corners(boxes1), rboxes_to_corners(boxes2)
    area_a, area_b = boxes1[:, 2:4].prod(-1), boxes2[:, 2:4].prod(-1)
    if not aligned:
        a, b = a[:, None], b[None, :]
        area_a, area_b = area_a[:, None], area_b[None, :]
    intersection = _intersection_area(a, b).clamp_min(0)
    intersection = torch.minimum(intersection, torch.minimum(area_a, area_b))
    return (intersection / (area_a + area_b - intersection).clamp_min(1e-8)).clamp(0, 1)


@torch.no_grad()
def rotated_nms(boxes, scores, labels, threshold=0.5):

    keep = []
    for label in labels.unique():
        order = (labels == label).nonzero(as_tuple=True)[0]
        order = order[scores[order].argsort(descending=True)]
        while order.numel():
            current = order[0]
            keep.append(current)
            if order.numel() == 1:
                break
            overlaps = rotated_iou(boxes[current.unsqueeze(0)], boxes[order[1:]])[0]
            order = order[1:][overlaps <= threshold]
    if not keep:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    keep = torch.stack(keep)
    return keep[scores[keep].argsort(descending=True)]
