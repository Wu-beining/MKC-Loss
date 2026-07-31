from __future__ import annotations

import copy
import random
from typing import List, Tuple

import networkx as nx
import numpy as np
import skimage.graph
import torch
import torch.nn as nn
from scipy.ndimage import binary_dilation
from skimage.draw import line
from skimage.morphology import skeletonize


def _pixel_graph(skeleton: np.ndarray) -> nx.Graph:
    skel = copy.deepcopy(np.uint8(skeleton))
    if min(skel.shape) < 3:
        return nx.Graph()

    skel[0, :] = 0
    skel[:, 0] = 0
    skel[-1, :] = 0
    skel[:, -1] = 0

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
    return graph


def _angle_degree(center, p0, p1) -> float:
    p0c = np.sqrt((center[0] - p0[0]) ** 2 + (center[1] - p0[1]) ** 2)
    p1c = np.sqrt((center[0] - p1[0]) ** 2 + (center[1] - p1[1]) ** 2)
    p0p1 = np.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2)
    denom = 2 * p1c * p0c
    if denom == 0:
        return 0.0
    cos_value = np.clip((p1c**2 + p0c**2 - p0p1**2) / denom, -1.0, 1.0)
    return float(np.arccos(cos_value) * 180 / np.pi)


def _point_line_distance(center, p0, p1) -> float:
    denom = np.linalg.norm(p1 - p0)
    if denom == 0:
        return 0.0
    return float(np.linalg.norm(np.cross(p0 - center, center - p1)) / denom)


def _decimate_nodes_angle_distance(
    graph: nx.Graph,
    angle_range: Tuple[float, float] = (175, 185),
    dist: float = 3.0,
) -> nx.Graph:
    out = copy.deepcopy(graph)

    def one_pass() -> bool:
        nodes = list(out.nodes())
        np.random.shuffle(nodes)
        changed = False
        for node in nodes:
            if not out.has_node(node):
                continue
            adjacent = list(nx.neighbors(out, node))
            if node in adjacent:
                adjacent.remove(node)
            if len(adjacent) != 2:
                continue

            angle = _angle_degree(node, *adjacent)
            dist_line = _point_line_distance(np.array(node), np.array(adjacent[0]), np.array(adjacent[1]))
            if dist_line < dist or (angle_range[0] < angle < angle_range[1]):
                out.remove_node(node)
                out.add_edge(*adjacent)
                changed = True
        return changed

    while one_pass():
        pass
    return out


def _remove_close_nodes(graph: nx.Graph, dist: float = 10.0) -> nx.Graph:
    out = copy.deepcopy(graph)

    def one_pass() -> bool:
        changed = False
        for source, target in list(out.edges()):
            if not (out.has_node(source) and out.has_node(target)):
                continue
            edge_dist = np.sqrt((source[0] - target[0]) ** 2 + (source[1] - target[1]) ** 2)
            if edge_dist >= dist:
                continue

            for node, other in ((source, target), (target, source)):
                if not out.has_node(node) or len(out.edges(node)) != 2:
                    continue
                adjacent = list(nx.neighbors(out, node))
                if other in adjacent:
                    adjacent.remove(other)
                if len(adjacent) != 1:
                    continue
                neighbor = adjacent[0]
                d = np.sqrt((node[0] - neighbor[0]) ** 2 + (node[1] - neighbor[1]) ** 2)
                if d < dist:
                    out.remove_node(node)
                    out.add_edge(neighbor, other)
                    changed = True
                    break
        return changed

    while one_pass():
        pass
    return out


def _remove_small_dangling(graph: nx.Graph, length: float = 10.0) -> nx.Graph:
    out = copy.deepcopy(graph)
    for source, target in list(out.edges()):
        if not (out.has_node(source) and out.has_node(target)):
            continue
        edge_dist = np.sqrt((source[0] - target[0]) ** 2 + (source[1] - target[1]) ** 2)
        if edge_dist >= length:
            continue
        if len(out.edges(source)) == 1:
            out.remove_node(source)
        if out.has_node(target) and len(out.edges(target)) == 1:
            out.remove_node(target)
    return out


def _merge_close_intersections(graph: nx.Graph, dist: float = 10.0) -> nx.Graph:
    out = copy.deepcopy(graph)

    def one_pass() -> bool:
        changed = False
        for source, target in list(out.edges()):
            if not (out.has_node(source) and out.has_node(target)):
                continue
            edge_dist = np.sqrt((source[0] - target[0]) ** 2 + (source[1] - target[1]) ** 2)
            if edge_dist >= dist:
                continue
            if len(out.edges(source)) > 2 and len(out.edges(target)) > 2:
                adjacent = list(nx.neighbors(out, source))
                if target in adjacent:
                    adjacent.remove(target)
                out.remove_node(source)
                for node in adjacent:
                    out.add_edge(node, target)
                changed = True
        return changed

    while one_pass():
        pass
    return out


def _relabel_graph(graph: nx.Graph) -> nx.Graph:
    mapping = dict(zip(graph.nodes(), range(graph.number_of_nodes())))
    return nx.relabel_nodes(graph, mapping)


def _graph_from_skeleton_2d(skeleton: np.ndarray, simplify: bool = False) -> nx.Graph:
    raw_graph = _pixel_graph(skeleton)
    if raw_graph.number_of_nodes() == 0:
        return raw_graph
    if not simplify:
        return _relabel_graph(raw_graph)

    graph = raw_graph
    for _ in range(20):
        prev_nodes = graph.number_of_nodes()
        graph = _decimate_nodes_angle_distance(graph, angle_range=(175, 185), dist=3.0)
        graph = _remove_close_nodes(graph, dist=10.0)
        graph = _remove_small_dangling(graph, length=10.0)
        graph = _merge_close_intersections(graph, dist=10.0)
        if graph.number_of_nodes() == prev_nodes:
            break

    if graph.number_of_edges() == 0 and raw_graph.number_of_edges() > 0:
        graph = raw_graph

    return _relabel_graph(graph)


def _random_connected_pair(graph: nx.Graph):
    components = [list(comp) for comp in nx.connected_components(graph) if len(comp) > 1]
    if not components:
        return None
    component = random.choice(components)
    return tuple(random.sample(component, 2))


def _dilate_path_2d(shape: Tuple[int, int], path_points: List[np.ndarray], radius: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for p0, p1 in zip(path_points[:-1], path_points[1:]):
        r0, c0 = int(round(p0[1])), int(round(p0[0]))
        r1, c1 = int(round(p1[1])), int(round(p1[0]))
        rr, cc = line(r0, c0, r1, c1)
        valid = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        mask[rr[valid], cc[valid]] = 1

    if radius > 1 and mask.any():
        structure = np.ones((2 * int(radius) + 1, 2 * int(radius) + 1), dtype=bool)
        mask = binary_dilation(mask, structure=structure).astype(np.uint8)
    return mask


def _find_min_in_radius(cost_map: np.ndarray, point_xy, radius: int) -> Tuple[int, int]:
    x0, y0 = int(round(point_xy[0])), int(round(point_xy[1]))
    height, width = cost_map.shape
    y_min, y_max = max(0, y0 - radius), min(height, y0 + radius + 1)
    x_min, x_max = max(0, x0 - radius), min(width, x0 + radius + 1)
    sub = cost_map[y_min:y_max, x_min:x_max]
    if sub.size == 0 or not np.isfinite(sub).any():
        return max(0, min(y0, height - 1)), max(0, min(x0, width - 1))
    safe = np.where(np.isfinite(sub), sub, np.inf)
    local_y, local_x = np.unravel_index(np.argmin(safe), safe.shape)
    return y_min + int(local_y), x_min + int(local_x)


class CAPE2DLoss(nn.Module):
    """2D CAPE path loss adapted from NeuraVisionLab/CAPE for binary maps.

    The selected shortest path is computed on a detached CPU cost map, while the
    final path cost is gathered from the torch tensor so gradients still flow to
    the pixels traversed by the selected path.
    """

    def __init__(
        self,
        window_size: int = 128,
        dilation_radius: int = 10,
        shifting_radius: int = 5,
        max_paths_per_window: int = 4,
        max_windows_per_image: int = 0,
        simplify_graph: bool = False,
        normalize_path: bool = True,
        min_skeleton_pixels: int = 8,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.dilation_radius = int(dilation_radius)
        self.shifting_radius = int(shifting_radius)
        self.max_paths_per_window = int(max_paths_per_window)
        self.max_windows_per_image = int(max_windows_per_image)
        self.simplify_graph = bool(simplify_graph)
        self.normalize_path = bool(normalize_path)
        self.min_skeleton_pixels = int(min_skeleton_pixels)

    def _path_cost(self, cost_tensor: torch.Tensor, path_points: List[np.ndarray]) -> torch.Tensor:
        cost_np = cost_tensor.detach().float().cpu().numpy()
        corridor = _dilate_path_2d(cost_np.shape, path_points, self.dilation_radius)
        if not corridor.any():
            return cost_tensor.new_zeros(())

        route_cost = np.where(corridor > 0, np.maximum(cost_np, 1e-5), np.inf)
        start = _find_min_in_radius(route_cost, path_points[0], self.shifting_radius)
        end = _find_min_in_radius(route_cost, path_points[-1], self.shifting_radius)

        try:
            coords, _ = skimage.graph.route_through_array(
                route_cost,
                start=start,
                end=end,
                fully_connected=True,
                geometric=True,
            )
        except Exception:
            return cost_tensor.new_zeros(())

        if not coords:
            return cost_tensor.new_zeros(())

        coords_np = np.asarray(coords, dtype=np.int64)
        rows = torch.as_tensor(coords_np[:, 0], device=cost_tensor.device, dtype=torch.long)
        cols = torch.as_tensor(coords_np[:, 1], device=cost_tensor.device, dtype=torch.long)
        path_cost = torch.sum(cost_tensor[rows, cols] ** 2)
        if self.normalize_path:
            path_cost = path_cost / max(int(rows.numel()), 1)
        return path_cost

    def _window_loss(self, foreground_prob: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, int]:
        gt_np = target.detach().cpu().numpy().astype(np.uint8)
        if int(gt_np.sum()) < self.min_skeleton_pixels:
            return foreground_prob.new_zeros(()), 0

        skeleton = skeletonize(gt_np > 0)
        if int(skeleton.sum()) < self.min_skeleton_pixels:
            return foreground_prob.new_zeros(()), 0

        graph = _graph_from_skeleton_2d(skeleton, simplify=self.simplify_graph)
        if graph.number_of_edges() == 0:
            return foreground_prob.new_zeros(()), 0

        work_graph = graph.copy()
        cost_tensor = 1.0 - foreground_prob
        loss = foreground_prob.new_zeros(())
        paths_used = 0

        while work_graph.number_of_edges() > 0:
            if self.max_paths_per_window > 0 and paths_used >= self.max_paths_per_window:
                break
            pair = _random_connected_pair(work_graph)
            if pair is None:
                break
            node_a, node_b = pair

            try:
                path_nodes = nx.shortest_path(work_graph, node_a, node_b)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                break
            if len(path_nodes) < 2:
                break

            path_points = [work_graph.nodes[node]["pos"] for node in path_nodes]
            loss = loss + self._path_cost(cost_tensor, path_points)
            work_graph.remove_edges_from(zip(path_nodes[:-1], path_nodes[1:]))
            paths_used += 1

        if paths_used > 0:
            loss = loss / paths_used
        return loss, paths_used

    def forward(self, foreground_prob: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, int]:
        if foreground_prob.ndim != 3 or target.ndim != 3:
            raise ValueError("CAPE2DLoss expects foreground_prob and target shaped [B, H, W].")

        batch_size, height, width = foreground_prob.shape
        win = self.window_size
        usable_h = (height // win) * win
        usable_w = (width // win) * win
        if usable_h <= 0 or usable_w <= 0:
            return foreground_prob.new_zeros(()), 0

        total = foreground_prob.new_zeros(())
        windows_used = 0

        for b_idx in range(batch_size):
            windows = []
            for y0 in range(0, usable_h, win):
                for x0 in range(0, usable_w, win):
                    y1, x1 = y0 + win, x0 + win
                    if int(target[b_idx, y0:y1, x0:x1].sum().detach().cpu()) >= self.min_skeleton_pixels:
                        windows.append((y0, x0))

            if self.max_windows_per_image > 0 and len(windows) > self.max_windows_per_image:
                windows = random.sample(windows, self.max_windows_per_image)

            for y0, x0 in windows:
                y1, x1 = y0 + win, x0 + win
                window_prob = foreground_prob[b_idx, y0:y1, x0:x1]
                window_gt = target[b_idx, y0:y1, x0:x1]
                window_loss, paths_used = self._window_loss(window_prob, window_gt)
                if paths_used > 0:
                    total = total + window_loss
                    windows_used += 1

        if windows_used > 0:
            total = total / windows_used
        return total, windows_used
