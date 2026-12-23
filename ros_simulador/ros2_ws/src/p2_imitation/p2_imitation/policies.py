import math
import os
from abc import ABC, abstractmethod

import numpy as np


class Policy(ABC):
    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def act(self, observation):
        raise NotImplementedError

    def set_front_indices(self, indices):
        """Called by the node with the LiDAR beams that look forward.

        Learned models ignore it; it only matters for the hand-written policy.
        """


class ReactivePolicy(Policy):
    """Controlador reactivo de respaldo: se usa si no hay modelo que cargar."""

    def __init__(self, max_linear_speed=0.26, max_angular_speed=1.0,
                 stop_distance=0.15, slow_angle=0.6, k_theta=1.0,
                 lidar_beams=180, front_beams=31, min_front_range=0.20,
                 lidar_max_range=8.0, **kwargs):
        self.max_linear_speed = float(max_linear_speed)
        self.max_angular_speed = float(max_angular_speed)
        self.stop_distance = float(stop_distance)
        self.slow_angle = min(max(float(slow_angle), 0.0), math.pi - 0.01)
        self.k_theta = float(k_theta)
        self.lidar_beams = int(lidar_beams)
        self.front_beams = int(front_beams)
        self.min_front_range = float(min_front_range)
        self.front_indices = None

    def reset(self):
        pass

    def set_front_indices(self, indices):
        self.front_indices = None if indices is None else np.asarray(indices, dtype=int)

    def act(self, observation):
        distance = float(observation[-2])
        angle = float(observation[-1])
        lidar = observation[:self.lidar_beams]
        if distance <= self.stop_distance:
            return 0.0, 0.0
        if self.front_indices is not None:
            front = lidar[self.front_indices]
        else:
            count = min(self.front_beams, lidar.size)
            start = max(0, lidar.size // 2 - count // 2)
            front = lidar[start:start + count]
        if front.size and float(np.min(front)) < self.min_front_range:
            direction = 1.0 if angle >= 0.0 else -1.0
            return 0.0, direction * self.max_angular_speed
        angular = float(np.clip(self.k_theta * angle,
                                -self.max_angular_speed, self.max_angular_speed))
        if abs(angle) >= self.slow_angle:
            linear = self.max_linear_speed * max(
                0.0, 1.0 - (abs(angle) - self.slow_angle) / (math.pi - self.slow_angle)
            )
        else:
            linear = self.max_linear_speed
        return linear, angular


class TorchScriptPolicy(Policy):
    """Carga y ejecuta el modelo entrenado, exportado a TorchScript (.pt)."""

    def __init__(self, model_path, device='cpu', torch_num_threads=1, **kwargs):
        import torch
        self._torch = torch
        self._device = torch.device(device)
        try:
            torch.set_num_threads(int(torch_num_threads))
        except Exception:
            pass
        try:
            self._model = torch.jit.load(model_path, map_location=self._device)
        except Exception as exc:
            raise RuntimeError(
                f'{model_path} no es un modelo TorchScript ({exc}). Exportalo con '
                'torch.jit.script/trace + save; un state_dict no se puede cargar.'
            ) from exc
        self._model.eval()

    def reset(self):
        pass

    def act(self, observation):
        torch = self._torch
        with torch.no_grad():
            tensor = torch.from_numpy(np.asarray(observation, dtype=np.float32))
            tensor = tensor.unsqueeze(0).to(self._device)   # (182,) -> (1, 182)
            output = self._model(tensor)
            output = output.detach().cpu().numpy().reshape(-1)
        return float(output[0]), float(output[1])


def build_policy(policy_type='auto', model_path='', config=None,
                 fallback_to_reactive=True, logger=None):
    """Elige la politica: con 'auto' usa el modelo si existe un .pt, si no la reactiva.

    Si el modelo no se puede cargar, cae a la reactiva (salvo fallback_to_reactive=False).
    """
    cfg = dict(config or {})
    requested = (policy_type or 'auto').lower()
    path = model_path if (model_path and os.path.isfile(model_path)) else ''
    if requested == 'auto':
        requested = 'torchscript' if path else 'reactive'
    try:
        if requested == 'reactive':
            policy = ReactivePolicy(**cfg)
        elif requested == 'torchscript':
            policy = TorchScriptPolicy(path, **cfg)
        else:
            raise ValueError(f'policy_type desconocido: {policy_type}')
    except Exception as exc:
        if not fallback_to_reactive:
            raise
        if logger is not None:
            logger.warning(f'no se pudo cargar la politica {requested!r} ({exc}); '
                           'se usa la reactiva')
        policy = ReactivePolicy(**cfg)
        requested = 'reactive'
    if logger is not None:
        logger.info(f'policy_type={requested} model_path={path or "<none>"}')
    return policy
