from __future__ import annotations

import copy
import heapq
import random
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from skimage.draw import line
from skimage.morphology import skeletonize

from src.losses.cbdice_loss import SoftCbDiceLoss


class MultiClassDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * target_oh).sum(dims)
        cardinality = probs.sum(dims) + target_oh.sum(dims)
        dice = (2.0 * inter + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class DiceCELoss(nn.Module):
    def __init__(self, w_dice: float = 1.0, w_ce: float = 1.0) -> None:
        super().__init__()
        self.w_dice = float(w_dice)
        self.w_ce = float(w_ce)
        self.dice = MultiClassDiceLoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        loss_dice = self.dice(logits, target)
        loss_ce = self.ce(logits, target)
        total = self.w_dice * loss_dice + self.w_ce * loss_ce
        return total, {
            "loss_dice": float(loss_dice.detach().cpu()),
            "loss_ce": float(loss_ce.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img: torch.Tensor, iters: int) -> torch.Tensor:
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(int(iters)):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class CLDiceLoss(nn.Module):
    def __init__(self, iters: int = 10, smooth: float = 1e-6, ignore_background: bool = True) -> None:
        super().__init__()
        self.iters = int(iters)
        self.smooth = float(smooth)
        self.ignore_background = bool(ignore_background)

    def forward(self, probs: torch.Tensor, target_oh: torch.Tensor) -> torch.Tensor:
        if self.ignore_background and probs.shape[1] > 1:
            probs = probs[:, 1:, :, :]
            target_oh = target_oh[:, 1:, :, :]
        skel_pred = _soft_skel(probs, self.iters)
        skel_true = _soft_skel(target_oh, self.iters)
        tprec = (torch.sum(skel_pred * target_oh) + self.smooth) / (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_true * probs) + self.smooth) / (torch.sum(skel_true) + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
        return 1.0 - cl_dice


class CombinedDiceCEClDice(nn.Module):
    def __init__(self, w_dice: float, w_ce: float, w_cldice: float, num_classes: int):
        super().__init__()
        self.base = DiceCELoss(w_dice=w_dice, w_ce=w_ce)
        self.cldice = CLDiceLoss()
        self.w_cldice = float(w_cldice)
        self.num_classes = int(num_classes)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)
        probs = torch.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        loss_cldice = self.cldice(probs, target_oh)
        total = total + self.w_cldice * loss_cldice
        stats["loss_cldice"] = float(loss_cldice.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


class CombinedDiceCECbDice(nn.Module):
    def __init__(
        self,
        w_dice: float,
        w_ce: float,
        w_cbdice: float,
        cbdice_iterations: int = 10,
    ) -> None:
        super().__init__()
        self.base = DiceCELoss(w_dice=w_dice, w_ce=w_ce)
        self.cbdice = SoftCbDiceLoss(iterations=cbdice_iterations)
        self.w_cbdice = float(w_cbdice)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)
        loss_cbdice = self.cbdice(logits, target)
        total = total + self.w_cbdice * loss_cbdice
        stats["loss_cbdice"] = float(loss_cbdice.detach().cpu())
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


def _sobel_grad(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    return F.conv2d(x, kx, padding=1), F.conv2d(x, ky, padding=1)


class MKCLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        w_dice: float = 1.0,
        alpha: float = 1.0,
        beta: float = 0.02,
        gamma: float = 0.05,
        kernel_type: str = "cauchy",
        sigma: float = 0.5,
        lambda_cdpf: float = 1.0,
        omega_mode: str = "inverse",
        omega_lambda: float = 0.2,
        ctm_smooth_sigma: float = 0.5,
        ignore_background: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.w_dice = float(w_dice)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.kernel_type = str(kernel_type).lower()
        self.sigma = float(sigma)
        self.lambda_cdpf = float(lambda_cdpf)
        self.omega_mode = str(omega_mode).lower()
        self.omega_lambda = float(omega_lambda)
        self.ctm_smooth_sigma = float(ctm_smooth_sigma)
        self.ignore_background = bool(ignore_background)
        self.eps = float(eps)
        self.dice = MultiClassDiceLoss()
        self.ce = nn.CrossEntropyLoss()

    def _potential_kernel(self, p_map: torch.Tensor) -> torch.Tensor:
        dist_like = torch.clamp(1.0 - p_map, min=0.0, max=1.0)
        if self.kernel_type == "gaussian":
            return torch.exp(-(dist_like**2) / (2.0 * self.sigma**2 + self.eps))
        if self.kernel_type == "yukawa":
            return torch.exp(-self.lambda_cdpf * dist_like) / (dist_like + self.eps)
        return 1.0 / (1.0 + (self.lambda_cdpf * dist_like) ** 2)

    def _omega(self, ctm_t: torch.Tensor) -> torch.Tensor:
        if self.omega_mode == "exp":
            return torch.exp(-self.omega_lambda * ctm_t)
        return 1.0 / (1.0 + self.omega_lambda * ctm_t)

    def _build_skeleton_and_ctm(self, target_bin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n, h, w = target_bin.shape
        skel_np = np.zeros((n, h, w), dtype=np.float32)
        ctm_np = np.zeros((n, h, w), dtype=np.float32)
        target_cpu = target_bin.detach().cpu().numpy().astype(np.uint8)
        for i in range(n):
            mask = target_cpu[i] > 0
            if not mask.any():
                continue
            skel_np[i] = skeletonize(mask).astype(np.float32)
            ctm = 2.0 * distance_transform_edt(mask).astype(np.float32)
            if self.ctm_smooth_sigma > 0:
                ctm = gaussian_filter(ctm, sigma=self.ctm_smooth_sigma)
            ctm_np[i] = ctm * mask.astype(np.float32)
        return torch.from_numpy(skel_np).to(target_bin.device), torch.from_numpy(ctm_np).to(target_bin.device)

    def _mkc_terms(self, probs: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        classes = list(range(self.num_classes))
        if self.ignore_background and len(classes) > 1:
            classes = classes[1:]
        sacmc_terms, otgc_terms = [], []
        for cls_idx in classes:
            target_bin = (target == cls_idx).float()
            p_cdpf = self._potential_kernel(probs[:, cls_idx])
            skel_t, ctm_t = self._build_skeleton_and_ctm(target_bin)
            mask = skel_t > 0.5
            omega_t = self._omega(ctm_t)
            num = (p_cdpf * omega_t * mask.float()).sum(dim=(1, 2))
            den = (omega_t * mask.float()).sum(dim=(1, 2)).clamp_min(self.eps)
            sacmc_terms.append((1.0 - num / den).mean())

            gx_p, gy_p = _sobel_grad(p_cdpf.unsqueeze(1))
            gx_c, gy_c = _sobel_grad(ctm_t.unsqueeze(1))
            gx_p, gy_p, gx_c, gy_c = gx_p.squeeze(1), gy_p.squeeze(1), gx_c.squeeze(1), gy_c.squeeze(1)
            norm = torch.sqrt(gx_c * gx_c + gy_c * gy_c + self.eps)
            tx, ty = -gy_c / norm, gx_c / norm
            val = (gx_p * tx + gy_p * ty).abs().pow(2)
            den2 = mask.float().sum(dim=(1, 2)).clamp_min(1.0)
            otgc_terms.append((val * mask.float()).sum(dim=(1, 2)).div(den2).mean())
        if not sacmc_terms:
            zero = probs.new_zeros(())
            return zero, zero
        return torch.stack(sacmc_terms).mean(), torch.stack(otgc_terms).mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        probs = torch.softmax(logits, dim=1)
        loss_dice = self.dice(logits, target)
        loss_ce = self.ce(logits, target)
        loss_sacmc, loss_otgc = self._mkc_terms(probs, target)
        total = self.w_dice * loss_dice + self.alpha * loss_ce + self.gamma * loss_sacmc + self.beta * loss_otgc
        return total, {
            "loss_dice": float(loss_dice.detach().cpu()),
            "loss_ce": float(loss_ce.detach().cpu()),
            "loss_sacmc": float(loss_sacmc.detach().cpu()),
            "loss_otgc": float(loss_otgc.detach().cpu()),
            "loss_total": float(total.detach().cpu()),
        }


def _pixel_graph(skeleton: np.ndarray) -> nx.Graph:
    skel = copy.deepcopy(np.uint8(skeleton))
    if min(skel.shape) < 3:
        return nx.Graph()
    skel[0, :] = skel[:, 0] = skel[-1, :] = skel[:, -1] = 0
    graph = nx.Graph()
    rows, cols = np.where(skel > 0)
    graph.add_nodes_from((int(row), int(col)) for row, col in zip(rows, cols))
    for row, col in list(graph.nodes()):
        patch = skel[row - 1 : row + 2, col - 1 : col + 2].copy()
        patch[1, 1] = 0
        for pr, pc in zip(*np.where(patch > 0)):
            nb = (row + int(pr) - 1, col + int(pc) - 1)
            if not graph.has_edge((row, col), nb):
                graph.add_edge((row, col), nb)
    for node, data in graph.nodes(data=True):
        data["pos"] = np.array(node)[::-1]
    return nx.relabel_nodes(graph, dict(zip(graph.nodes(), range(graph.number_of_nodes()))))


def _random_connected_pair(graph: nx.Graph):
    components = [list(comp) for comp in nx.connected_components(graph) if len(comp) > 1]
    if not components:
        return None
    return tuple(random.sample(random.choice(components), 2))


def _dilate_path(shape: Tuple[int, int], path_points: List[np.ndarray], radius: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for p0, p1 in zip(path_points[:-1], path_points[1:]):
        rr, cc = line(int(round(p0[1])), int(round(p0[0])), int(round(p1[1])), int(round(p1[0])))
        valid = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        mask[rr[valid], cc[valid]] = 1
    if radius > 1 and mask.any():
        mask = binary_dilation(mask, structure=np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)).astype(np.uint8)
    return mask


def _find_min_in_radius(cost_map: np.ndarray, point_xy, radius: int) -> Tuple[int, int]:
    x0, y0 = int(round(point_xy[0])), int(round(point_xy[1]))
    h, w = cost_map.shape
    y_min, y_max = max(0, y0 - radius), min(h, y0 + radius + 1)
    x_min, x_max = max(0, x0 - radius), min(w, x0 + radius + 1)
    sub = cost_map[y_min:y_max, x_min:x_max]
    if sub.size == 0 or not np.isfinite(sub).any():
        return max(0, min(y0, h - 1)), max(0, min(x0, w - 1))
    local_y, local_x = np.unravel_index(np.argmin(np.where(np.isfinite(sub), sub, np.inf)), sub.shape)
    return y_min + int(local_y), x_min + int(local_x)


def _safe_shortest_path(cost_map: np.ndarray, allowed: np.ndarray, start: Tuple[int, int], end: Tuple[int, int]) -> np.ndarray | None:
    """Pure Python 8-neighbour Dijkstra to avoid native route_through_array segfaults."""
    h, w = cost_map.shape
    sy, sx = int(start[0]), int(start[1])
    ey, ex = int(end[0]), int(end[1])
    if not (0 <= sy < h and 0 <= sx < w and 0 <= ey < h and 0 <= ex < w):
        return None
    if not allowed[sy, sx] or not allowed[ey, ex]:
        return None

    dist = np.full((h, w), np.inf, dtype=np.float32)
    prev_y = np.full((h, w), -1, dtype=np.int16)
    prev_x = np.full((h, w), -1, dtype=np.int16)
    dist[sy, sx] = float(cost_map[sy, sx])
    heap: list[tuple[float, int, int]] = [(float(dist[sy, sx]), sy, sx)]
    neighbours = [(-1, -1, 1.4142), (-1, 0, 1.0), (-1, 1, 1.4142), (0, -1, 1.0), (0, 1, 1.0), (1, -1, 1.4142), (1, 0, 1.0), (1, 1, 1.4142)]

    while heap:
        cur_dist, y, x = heapq.heappop(heap)
        if cur_dist != float(dist[y, x]):
            continue
        if y == ey and x == ex:
            break
        for dy, dx, step_len in neighbours:
            ny, nx_ = y + dy, x + dx
            if ny < 0 or ny >= h or nx_ < 0 or nx_ >= w or not allowed[ny, nx_]:
                continue
            step_cost = 0.5 * (float(cost_map[y, x]) + float(cost_map[ny, nx_])) * step_len
            new_dist = cur_dist + step_cost
            if new_dist < float(dist[ny, nx_]):
                dist[ny, nx_] = new_dist
                prev_y[ny, nx_] = y
                prev_x[ny, nx_] = x
                heapq.heappush(heap, (new_dist, ny, nx_))

    if not np.isfinite(dist[ey, ex]):
        return None

    coords = []
    y, x = ey, ex
    while y != -1 and x != -1:
        coords.append((y, x))
        if y == sy and x == sx:
            break
        py, px = int(prev_y[y, x]), int(prev_x[y, x])
        y, x = py, px
    if not coords or coords[-1] != (sy, sx):
        return None
    coords.reverse()
    return np.asarray(coords, dtype=np.int64)


class CAPE2DLoss(nn.Module):
    def __init__(
        self,
        window_size: int = 112,
        dilation_radius: int = 6,
        shifting_radius: int = 3,
        max_paths_per_window: int = 1,
        max_windows_per_image: int = 1,
        min_skeleton_pixels: int = 8,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.dilation_radius = int(dilation_radius)
        self.shifting_radius = int(shifting_radius)
        self.max_paths_per_window = int(max_paths_per_window)
        self.max_windows_per_image = int(max_windows_per_image)
        self.min_skeleton_pixels = int(min_skeleton_pixels)

    def _path_cost(self, cost_tensor: torch.Tensor, path_points: List[np.ndarray]) -> torch.Tensor:
        cost_np = cost_tensor.detach().float().cpu().numpy()
        corridor = _dilate_path(cost_np.shape, path_points, self.dilation_radius).astype(bool)
        if not corridor.any():
            return cost_tensor.new_zeros(())
        route_cost = np.maximum(cost_np, 1e-5).astype(np.float32, copy=False)
        masked_cost = np.where(corridor, route_cost, np.inf)
        start = _find_min_in_radius(masked_cost, path_points[0], self.shifting_radius)
        end = _find_min_in_radius(masked_cost, path_points[-1], self.shifting_radius)
        coords_np = _safe_shortest_path(route_cost, corridor, start=start, end=end)
        if coords_np is None or coords_np.size == 0:
            fallback = np.asarray(
                [(int(round(point[1])), int(round(point[0]))) for point in path_points],
                dtype=np.int64,
            )
            valid = (
                (fallback[:, 0] >= 0)
                & (fallback[:, 0] < cost_np.shape[0])
                & (fallback[:, 1] >= 0)
                & (fallback[:, 1] < cost_np.shape[1])
            )
            coords_np = fallback[valid]
        if coords_np.size == 0:
            return cost_tensor.new_zeros(())
        rows = torch.as_tensor(coords_np[:, 0], device=cost_tensor.device)
        cols = torch.as_tensor(coords_np[:, 1], device=cost_tensor.device)
        return torch.sum(cost_tensor[rows, cols] ** 2) / max(int(rows.numel()), 1)

    def _window_loss(self, foreground_prob: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, int]:
        gt_np = target.detach().cpu().numpy().astype(np.uint8)
        if int(gt_np.sum()) < self.min_skeleton_pixels:
            return foreground_prob.new_zeros(()), 0
        skel = skeletonize(gt_np > 0)
        if int(skel.sum()) < self.min_skeleton_pixels:
            return foreground_prob.new_zeros(()), 0
        graph = _pixel_graph(skel)
        if graph.number_of_edges() == 0:
            return foreground_prob.new_zeros(()), 0
        work_graph = graph.copy()
        cost_tensor = 1.0 - foreground_prob
        loss = foreground_prob.new_zeros(())
        paths_used = 0
        while work_graph.number_of_edges() > 0 and paths_used < self.max_paths_per_window:
            pair = _random_connected_pair(work_graph)
            if pair is None:
                break
            try:
                path_nodes = nx.shortest_path(work_graph, pair[0], pair[1])
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                break
            path_points = [work_graph.nodes[node]["pos"] for node in path_nodes]
            loss = loss + self._path_cost(cost_tensor, path_points)
            work_graph.remove_edges_from(zip(path_nodes[:-1], path_nodes[1:]))
            paths_used += 1
        return (loss / paths_used, paths_used) if paths_used > 0 else (loss, 0)

    def forward(self, foreground_prob: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, int]:
        if foreground_prob.ndim != 3 or target.ndim != 3:
            raise ValueError("CAPE2DLoss expects tensors shaped [B, H, W].")
        bsz, height, width = foreground_prob.shape
        win = self.window_size
        total = foreground_prob.new_zeros(())
        windows_used = 0
        for b_idx in range(bsz):
            windows = []
            for y0 in range(0, (height // win) * win, win):
                for x0 in range(0, (width // win) * win, win):
                    if int(target[b_idx, y0 : y0 + win, x0 : x0 + win].sum().detach().cpu()) >= self.min_skeleton_pixels:
                        windows.append((y0, x0))
            if self.max_windows_per_image > 0 and len(windows) > self.max_windows_per_image:
                windows = random.sample(windows, self.max_windows_per_image)
            for y0, x0 in windows:
                loss, used = self._window_loss(foreground_prob[b_idx, y0 : y0 + win, x0 : x0 + win], target[b_idx, y0 : y0 + win, x0 : x0 + win])
                if used > 0:
                    total = total + loss
                    windows_used += 1
        return (total / windows_used, windows_used) if windows_used > 0 else (total, 0)


class CombinedDiceCECAPE(nn.Module):
    def __init__(
        self,
        w_dice: float,
        w_ce: float,
        w_cape: float,
        cape_window_size: int,
        cape_dilation_radius: int,
        cape_shifting_radius: int,
        cape_max_paths_per_window: int,
        cape_max_windows_per_image: int,
        cape_warmup_steps: int,
        cape_every: int,
        cape_foreground_class: int,
    ) -> None:
        super().__init__()
        self.base = DiceCELoss(w_dice=w_dice, w_ce=w_ce)
        self.cape = CAPE2DLoss(
            window_size=cape_window_size,
            dilation_radius=cape_dilation_radius,
            shifting_radius=cape_shifting_radius,
            max_paths_per_window=cape_max_paths_per_window,
            max_windows_per_image=cape_max_windows_per_image,
        )
        self.w_cape = float(w_cape)
        self.cape_warmup_steps = int(cape_warmup_steps)
        self.cape_every = max(1, int(cape_every))
        self.cape_foreground_class = int(cape_foreground_class)
        self._step = 0

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        total, stats = self.base(logits, target)
        cape_loss = logits.new_zeros(())
        cape_windows = 0
        should_compute = (
            self.training
            and torch.is_grad_enabled()
            and self.w_cape > 0
            and self._step >= self.cape_warmup_steps
            and (self._step - self.cape_warmup_steps) % self.cape_every == 0
        )
        if should_compute:
            probs = torch.softmax(logits, dim=1)[:, self.cape_foreground_class].float()
            cape_loss, cape_windows = self.cape(probs, (target == self.cape_foreground_class).long())
            total = total + self.w_cape * cape_loss
        if self.training and torch.is_grad_enabled():
            self._step += 1
        stats["loss_cape"] = float(cape_loss.detach().cpu())
        stats["cape_windows"] = float(cape_windows)
        stats["cape_step"] = float(self._step)
        stats["loss_total"] = float(total.detach().cpu())
        return total, stats


def _get(cfg, key: str, default):
    try:
        return getattr(cfg, key)
    except AttributeError:
        return default


def build_loss(cfg_loss, num_classes: int):
    name = str(cfg_loss.name).lower()
    if name == "dice_ce" and not bool(_get(cfg_loss, "use_cldice", False)):
        return DiceCELoss(w_dice=float(cfg_loss.w_dice), w_ce=float(cfg_loss.w_ce))
    if name in {"dice_ce", "dice_ce_cldice"} and bool(_get(cfg_loss, "use_cldice", False)):
        return CombinedDiceCEClDice(
            w_dice=float(cfg_loss.w_dice),
            w_ce=float(cfg_loss.w_ce),
            w_cldice=float(_get(cfg_loss, "w_cldice", 0.2)),
            num_classes=num_classes,
        )
    if name in {"cbdice", "dice_ce_cbdice"}:
        return CombinedDiceCECbDice(
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            w_ce=float(_get(cfg_loss, "w_ce", 1.0)),
            w_cbdice=float(_get(cfg_loss, "w_cbdice", 1.0)),
            cbdice_iterations=int(_get(cfg_loss, "cbdice_iterations", 10)),
        )
    if name in {"mkc", "mkc_loss"}:
        return MKCLoss(
            num_classes=num_classes,
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            alpha=float(_get(cfg_loss, "alpha", 1.0)),
            beta=float(_get(cfg_loss, "beta", 0.02)),
            gamma=float(_get(cfg_loss, "gamma", 0.05)),
            kernel_type=str(_get(cfg_loss, "mkc_kernel", "cauchy")),
            sigma=float(_get(cfg_loss, "mkc_sigma", 0.5)),
            lambda_cdpf=float(_get(cfg_loss, "mkc_lambda", 1.0)),
            omega_mode=str(_get(cfg_loss, "mkc_omega_mode", "inverse")),
            omega_lambda=float(_get(cfg_loss, "mkc_omega_lambda", 0.2)),
            ctm_smooth_sigma=float(_get(cfg_loss, "mkc_ctm_smooth_sigma", 0.5)),
            ignore_background=bool(_get(cfg_loss, "ignore_background", True)),
        )
    if name in {"cape", "dice_ce_cape"}:
        return CombinedDiceCECAPE(
            w_dice=float(_get(cfg_loss, "w_dice", 1.0)),
            w_ce=float(_get(cfg_loss, "w_ce", 1.0)),
            w_cape=float(_get(cfg_loss, "w_cape", 0.05)),
            cape_window_size=int(_get(cfg_loss, "cape_window_size", 112)),
            cape_dilation_radius=int(_get(cfg_loss, "cape_dilation_radius", 6)),
            cape_shifting_radius=int(_get(cfg_loss, "cape_shifting_radius", 3)),
            cape_max_paths_per_window=int(_get(cfg_loss, "cape_max_paths_per_window", 1)),
            cape_max_windows_per_image=int(_get(cfg_loss, "cape_max_windows_per_image", 1)),
            cape_warmup_steps=int(_get(cfg_loss, "cape_warmup_steps", 300)),
            cape_every=int(_get(cfg_loss, "cape_every", 8)),
            cape_foreground_class=int(_get(cfg_loss, "cape_foreground_class", 1)),
        )
    raise ValueError(f"Unsupported loss config: {cfg_loss.name}")
