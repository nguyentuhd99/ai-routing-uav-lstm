"""
Mô phỏng vật lý của máy bay không người lái (UAV/Drone)
Bao gồm: động học, động lực học, và các ràng buộc vật lý
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List


@dataclass
class DroneState:
    """Trạng thái của drone"""
    position: np.ndarray  # [x, y, z] (m)
    velocity: np.ndarray  # [vx, vy, vz] (m/s)
    acceleration: np.ndarray  # [ax, ay, az] (m/s^2)
    orientation: np.ndarray  # [roll, pitch, yaw] (rad)
    angular_velocity: np.ndarray  # [wx, wy, wz] (rad/s)


class DronePhysics:
    """Mô phỏng vật lý của drone"""

    def __init__(
        self,
        mass: float = 1.5,  # kg
        drag_coefficient: float = 0.1,
        max_thrust: float = 25.0,  # N
        max_tilt_angle: float = np.pi / 6,  # 30 degrees
        arm_length: float = 0.25,  # m
    ):
        """
        Khởi tạo các thông số vật lý của drone

        Args:
            mass: Khối lượng drone (kg)
            drag_coefficient: Hệ số cản không khí
            max_thrust: Lực đẩy tối đa (N)
            max_tilt_angle: Góc nghiêng tối đa (rad)
            arm_length: Độ dài cánh tay rotor (m)
        """
        self.mass = mass
        self.drag_coefficient = drag_coefficient
        self.max_thrust = max_thrust
        self.max_tilt_angle = max_tilt_angle
        self.arm_length = arm_length

        # Hằng số vật lý
        self.gravity = 9.81  # m/s^2

        # Moment of inertia (kg*m^2) - xấp xỉ cho quadcopter
        self.inertia = np.array([
            0.01,  # Ixx
            0.01,  # Iyy
            0.02   # Izz
        ])

        # Khởi tạo trạng thái
        self.state = DroneState(
            position=np.zeros(3),
            velocity=np.zeros(3),
            acceleration=np.zeros(3),
            orientation=np.zeros(3),
            angular_velocity=np.zeros(3)
        )

    def set_state(
        self,
        position: np.ndarray = None,
        velocity: np.ndarray = None,
        orientation: np.ndarray = None
    ):
        """Thiết lập trạng thái ban đầu của drone"""
        if position is not None:
            self.state.position = np.array(position, dtype=float)
        if velocity is not None:
            self.state.velocity = np.array(velocity, dtype=float)
        if orientation is not None:
            self.state.orientation = np.array(orientation, dtype=float)

    def compute_forces(self, control_input: np.ndarray) -> np.ndarray:
        """
        Tính toán các lực tác động lên drone

        Args:
            control_input: [thrust, roll, pitch, yaw_rate]
                - thrust: Lực đẩy tổng (0-1, normalized)
                - roll: Góc nghiêng trái/phải (rad)
                - pitch: Góc nghiêng trước/sau (rad)
                - yaw_rate: Tốc độ xoay quanh trục z (rad/s)

        Returns:
            Lực tổng [Fx, Fy, Fz] (N)
        """
        thrust, roll, pitch, yaw_rate = control_input

        # Giới hạn thrust
        thrust = np.clip(thrust, 0.0, 1.0) * self.max_thrust

        # Giới hạn góc nghiêng
        roll = np.clip(roll, -self.max_tilt_angle, self.max_tilt_angle)
        pitch = np.clip(pitch, -self.max_tilt_angle, self.max_tilt_angle)

        # Cập nhật orientation
        self.state.orientation[0] = roll
        self.state.orientation[1] = pitch
        self.state.angular_velocity[2] = yaw_rate

        # Ma trận xoay từ body frame sang world frame
        yaw = self.state.orientation[2]
        R = self.rotation_matrix(roll, pitch, yaw)

        # Lực đẩy trong body frame
        thrust_body = np.array([0, 0, thrust])

        # Chuyển sang world frame
        thrust_world = R @ thrust_body

        # Lực trọng trường
        gravity_force = np.array([0, 0, -self.mass * self.gravity])

        # Lực cản không khí (tỉ lệ với vận tốc^2)
        drag_force = -self.drag_coefficient * self.state.velocity * np.abs(self.state.velocity)

        # Tổng lực
        total_force = thrust_world + gravity_force + drag_force

        return total_force

    @staticmethod
    def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
        """Tạo ma trận xoay 3D từ góc Euler"""
        # Rotation matrix từ body frame sang world frame
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        R = np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
            [-sp, cp*sr, cp*cr]
        ])

        return R

    def update(self, control_input: np.ndarray, dt: float) -> DroneState:
        """
        Cập nhật trạng thái drone theo thời gian

        Args:
            control_input: [thrust, roll, pitch, yaw_rate]
            dt: Bước thời gian (s)

        Returns:
            Trạng thái mới của drone
        """
        # Tính lực
        force = self.compute_forces(control_input)

        # Gia tốc: F = ma
        self.state.acceleration = force / self.mass

        # Cập nhật vận tốc: v = v0 + a*dt
        self.state.velocity += self.state.acceleration * dt

        # Cập nhật vị trí: p = p0 + v*dt
        self.state.position += self.state.velocity * dt

        # Cập nhật góc yaw
        self.state.orientation[2] += self.state.angular_velocity[2] * dt

        # Normalize yaw angle to [-pi, pi]
        self.state.orientation[2] = np.arctan2(
            np.sin(self.state.orientation[2]),
            np.cos(self.state.orientation[2])
        )

        return self.state

    def get_state_vector(self) -> np.ndarray:
        """Lấy vector trạng thái đầy đủ"""
        return np.concatenate([
            self.state.position,
            self.state.velocity,
            self.state.orientation
        ])

    def get_sensor_data(self, noise_std: float = 0.01) -> dict:
        """
        Mô phỏng dữ liệu cảm biến với nhiễu

        Args:
            noise_std: Độ lệch chuẩn của nhiễu Gaussian

        Returns:
            Dictionary chứa dữ liệu cảm biến
        """
        noise = np.random.normal(0, noise_std, 3)

        return {
            'position': self.state.position + noise,
            'velocity': self.state.velocity + noise * 0.5,
            'orientation': self.state.orientation + noise * 0.1,
            'acceleration': self.state.acceleration + noise * 2.0,
            'angular_velocity': self.state.angular_velocity + noise * 0.2
        }

    def check_collision(self, obstacles: List[Tuple[np.ndarray, float]]) -> bool:
        """
        Kiểm tra va chạm với chướng ngại vật

        Args:
            obstacles: List của (center, radius) cho mỗi chướng ngại vật cầu

        Returns:
            True nếu có va chạm
        """
        drone_radius = 0.3  # m (bán kính an toàn của drone)

        for obs_center, obs_radius in obstacles:
            distance = np.linalg.norm(self.state.position - obs_center)
            if distance < (drone_radius + obs_radius):
                return True

        return False

    def is_stable(self, tolerance: float = 0.1) -> bool:
        """
        Kiểm tra drone có ổn định không

        Args:
            tolerance: Ngưỡng vận tốc để coi là ổn định (m/s)

        Returns:
            True nếu drone ổn định
        """
        velocity_magnitude = np.linalg.norm(self.state.velocity)
        angular_velocity_magnitude = np.linalg.norm(self.state.angular_velocity)

        return velocity_magnitude < tolerance and angular_velocity_magnitude < tolerance * 10
