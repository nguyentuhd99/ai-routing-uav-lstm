"""
Môi trường 3D cho mô phỏng bay của drone
Bao gồm: chướng ngại vật, ranh giới, và các điểm mục tiêu
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Obstacle:
    """Chướng ngại vật hình cầu"""
    center: np.ndarray  # [x, y, z]
    radius: float
    obstacle_type: str = "sphere"  # sphere, cylinder, box


@dataclass
class Waypoint:
    """Điểm đích"""
    position: np.ndarray  # [x, y, z]
    tolerance: float = 0.5  # Bán kính chấp nhận (m)


class Environment3D:
    """Môi trường 3D cho drone"""

    def __init__(
        self,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
            (-10, 10),  # x bounds
            (-10, 10),  # y bounds
            (0, 20)     # z bounds
        )
    ):
        """
        Khởi tạo môi trường

        Args:
            bounds: ((x_min, x_max), (y_min, y_max), (z_min, z_max))
        """
        self.bounds = bounds
        self.obstacles: List[Obstacle] = []
        self.waypoints: List[Waypoint] = []
        self.current_waypoint_index = 0

    def add_obstacle(
        self,
        center: np.ndarray,
        radius: float,
        obstacle_type: str = "sphere"
    ):
        """Thêm chướng ngại vật"""
        self.obstacles.append(Obstacle(
            center=np.array(center, dtype=float),
            radius=radius,
            obstacle_type=obstacle_type
        ))

    def add_waypoint(self, position: np.ndarray, tolerance: float = 0.5):
        """Thêm điểm đích"""
        self.waypoints.append(Waypoint(
            position=np.array(position, dtype=float),
            tolerance=tolerance
        ))

    def generate_random_obstacles(
        self,
        num_obstacles: int = 10,
        min_radius: float = 0.5,
        max_radius: float = 2.0,
        min_clearance: float = 1.0
    ):
        """
        Tạo chướng ngại vật ngẫu nhiên

        Args:
            num_obstacles: Số lượng chướng ngại vật
            min_radius: Bán kính tối thiểu
            max_radius: Bán kính tối đa
            min_clearance: Khoảng cách tối thiểu giữa các chướng ngại vật
        """
        self.obstacles.clear()

        for _ in range(num_obstacles):
            max_attempts = 100
            for attempt in range(max_attempts):
                # Tạo vị trí ngẫu nhiên
                x = np.random.uniform(self.bounds[0][0] + 2, self.bounds[0][1] - 2)
                y = np.random.uniform(self.bounds[1][0] + 2, self.bounds[1][1] - 2)
                z = np.random.uniform(self.bounds[2][0] + 2, self.bounds[2][1] - 2)
                center = np.array([x, y, z])

                radius = np.random.uniform(min_radius, max_radius)

                # Kiểm tra khoảng cách với các chướng ngại vật khác
                valid = True
                for obs in self.obstacles:
                    distance = np.linalg.norm(center - obs.center)
                    if distance < (radius + obs.radius + min_clearance):
                        valid = False
                        break

                if valid:
                    self.add_obstacle(center, radius)
                    break

    def generate_waypoint_path(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        num_waypoints: int = 5
    ):
        """
        Tạo đường đi từ điểm bắt đầu đến điểm kết thúc

        Args:
            start: Vị trí bắt đầu [x, y, z]
            goal: Vị trí kết thúc [x, y, z]
            num_waypoints: Số điểm trung gian
        """
        self.waypoints.clear()
        self.current_waypoint_index = 0

        # Tạo đường thẳng với một số biến thể
        for i in range(num_waypoints + 1):
            t = i / num_waypoints
            # Linear interpolation với một số nhiễu nhỏ
            position = start * (1 - t) + goal * t

            # Thêm biến thể ngẫu nhiên (trừ điểm đầu và cuối)
            if 0 < i < num_waypoints:
                noise = np.random.normal(0, 1.0, 3)
                noise[2] = abs(noise[2])  # Giữ độ cao dương
                position += noise

            # Đảm bảo trong giới hạn
            position = self.clamp_to_bounds(position)

            self.add_waypoint(position)

    def check_bounds(self, position: np.ndarray) -> bool:
        """
        Kiểm tra vị trí có trong giới hạn không

        Args:
            position: [x, y, z]

        Returns:
            True nếu trong giới hạn
        """
        x, y, z = position
        return (
            self.bounds[0][0] <= x <= self.bounds[0][1] and
            self.bounds[1][0] <= y <= self.bounds[1][1] and
            self.bounds[2][0] <= z <= self.bounds[2][1]
        )

    def clamp_to_bounds(self, position: np.ndarray) -> np.ndarray:
        """Giới hạn vị trí trong bounds"""
        clamped = position.copy()
        clamped[0] = np.clip(position[0], self.bounds[0][0], self.bounds[0][1])
        clamped[1] = np.clip(position[1], self.bounds[1][0], self.bounds[1][1])
        clamped[2] = np.clip(position[2], self.bounds[2][0], self.bounds[2][1])
        return clamped

    def check_collision(self, position: np.ndarray, drone_radius: float = 0.3) -> bool:
        """
        Kiểm tra va chạm với chướng ngại vật

        Args:
            position: Vị trí drone [x, y, z]
            drone_radius: Bán kính an toàn của drone

        Returns:
            True nếu có va chạm
        """
        for obs in self.obstacles:
            distance = np.linalg.norm(position - obs.center)
            if distance < (drone_radius + obs.radius):
                return True
        return False

    def get_current_waypoint(self) -> Optional[Waypoint]:
        """Lấy waypoint hiện tại"""
        if self.current_waypoint_index < len(self.waypoints):
            return self.waypoints[self.current_waypoint_index]
        return None

    def check_waypoint_reached(self, position: np.ndarray) -> bool:
        """
        Kiểm tra có đến waypoint hiện tại chưa

        Args:
            position: Vị trí hiện tại của drone

        Returns:
            True nếu đã đến waypoint
        """
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            return False

        distance = np.linalg.norm(position - waypoint.position)
        if distance <= waypoint.tolerance:
            self.current_waypoint_index += 1
            return True

        return False

    def get_next_waypoint(self) -> Optional[Waypoint]:
        """Lấy waypoint tiếp theo"""
        if self.current_waypoint_index + 1 < len(self.waypoints):
            return self.waypoints[self.current_waypoint_index + 1]
        return None

    def is_mission_complete(self) -> bool:
        """Kiểm tra nhiệm vụ hoàn thành chưa"""
        return self.current_waypoint_index >= len(self.waypoints)

    def get_obstacles_list(self) -> List[Tuple[np.ndarray, float]]:
        """Lấy danh sách chướng ngại vật dưới dạng (center, radius)"""
        return [(obs.center, obs.radius) for obs in self.obstacles]

    def get_distance_to_nearest_obstacle(self, position: np.ndarray) -> float:
        """Tính khoảng cách đến chướng ngại vật gần nhất"""
        if not self.obstacles:
            return float('inf')

        min_distance = float('inf')
        for obs in self.obstacles:
            distance = np.linalg.norm(position - obs.center) - obs.radius
            min_distance = min(min_distance, distance)

        return max(0, min_distance)

    def get_state_info(self) -> dict:
        """Lấy thông tin trạng thái môi trường"""
        return {
            'num_obstacles': len(self.obstacles),
            'num_waypoints': len(self.waypoints),
            'current_waypoint': self.current_waypoint_index,
            'mission_complete': self.is_mission_complete(),
            'bounds': self.bounds
        }

    def reset(self):
        """Reset môi trường"""
        self.current_waypoint_index = 0


class ObstacleAvoidance:
    """Thuật toán tránh chướng ngại vật"""

    @staticmethod
    def potential_field(
        position: np.ndarray,
        goal: np.ndarray,
        obstacles: List[Obstacle],
        k_att: float = 1.0,
        k_rep: float = 5.0,
        d0: float = 3.0
    ) -> np.ndarray:
        """
        Trường thế năng nhân tạo (Artificial Potential Field)

        Args:
            position: Vị trí hiện tại
            goal: Vị trí mục tiêu
            obstacles: Danh sách chướng ngại vật
            k_att: Hệ số hút về mục tiêu
            k_rep: Hệ số đẩy từ chướng ngại vật
            d0: Khoảng cách ảnh hưởng của chướng ngại vật

        Returns:
            Vector lực tổng
        """
        # Lực hút về mục tiêu
        f_att = k_att * (goal - position)

        # Lực đẩy từ chướng ngại vật
        f_rep = np.zeros(3)
        for obs in obstacles:
            diff = position - obs.center
            distance = np.linalg.norm(diff)

            if distance < d0 and distance > 0:
                # Lực đẩy tỉ lệ nghịch với khoảng cách
                magnitude = k_rep * (1.0/distance - 1.0/d0) * (1.0/distance**2)
                f_rep += magnitude * (diff / distance)

        return f_att + f_rep
