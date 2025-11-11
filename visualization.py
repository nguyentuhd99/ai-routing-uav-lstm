"""
Trực quan hóa mô phỏng bay của drone trong không gian 3D
Sử dụng matplotlib để vẽ đường bay, chướng ngại vật, và waypoints
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import List, Optional
import matplotlib.patches as mpatches


class DroneVisualizer:
    """Trực quan hóa drone và môi trường 3D"""

    def __init__(self, environment, figsize=(12, 8)):
        """
        Khởi tạo visualizer

        Args:
            environment: Environment3D object
            figsize: Kích thước figure
        """
        self.environment = environment
        self.fig = plt.figure(figsize=figsize)
        self.ax = self.fig.add_subplot(111, projection='3d')

        # Lịch sử đường bay
        self.trajectory_history = []

        # Thiết lập bounds
        self.setup_plot()

    def setup_plot(self):
        """Thiết lập các thông số cơ bản của plot"""
        bounds = self.environment.bounds

        self.ax.set_xlim(bounds[0])
        self.ax.set_ylim(bounds[1])
        self.ax.set_zlim(bounds[2])

        self.ax.set_xlabel('X (m)', fontsize=10)
        self.ax.set_ylabel('Y (m)', fontsize=10)
        self.ax.set_zlabel('Z (m)', fontsize=10)
        self.ax.set_title('Mô phỏng bay UAV/Drone', fontsize=14, fontweight='bold')

        # Grid
        self.ax.grid(True, alpha=0.3)

        # Set viewing angle
        self.ax.view_init(elev=20, azim=45)

    def draw_obstacles(self):
        """Vẽ các chướng ngại vật"""
        for obs in self.environment.obstacles:
            self.draw_sphere(obs.center, obs.radius, color='red', alpha=0.3)

    def draw_sphere(self, center, radius, color='red', alpha=0.3, resolution=20):
        """Vẽ hình cầu"""
        u = np.linspace(0, 2 * np.pi, resolution)
        v = np.linspace(0, np.pi, resolution)
        x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
        y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
        z = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))

        self.ax.plot_surface(x, y, z, color=color, alpha=alpha, edgecolor='none')

    def draw_waypoints(self):
        """Vẽ các waypoints"""
        if not self.environment.waypoints:
            return

        # Vẽ tất cả waypoints
        positions = np.array([wp.position for wp in self.environment.waypoints])
        self.ax.scatter(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            c='green',
            marker='*',
            s=200,
            label='Waypoints',
            edgecolors='black',
            linewidths=1
        )

        # Đánh số waypoints
        for i, wp in enumerate(self.environment.waypoints):
            self.ax.text(
                wp.position[0],
                wp.position[1],
                wp.position[2] + 0.5,
                f'W{i+1}',
                fontsize=9,
                fontweight='bold'
            )

        # Vẽ đường nối giữa các waypoints
        if len(positions) > 1:
            self.ax.plot(
                positions[:, 0],
                positions[:, 1],
                positions[:, 2],
                'g--',
                alpha=0.4,
                linewidth=1,
                label='Planned Path'
            )

    def draw_drone(self, position, orientation=None, scale=0.3):
        """
        Vẽ drone tại vị trí hiện tại

        Args:
            position: Vị trí [x, y, z]
            orientation: Hướng [roll, pitch, yaw]
            scale: Kích thước drone
        """
        x, y, z = position

        # Vẽ thân drone (hình chữ thập)
        if orientation is not None:
            yaw = orientation[2]
        else:
            yaw = 0

        # 4 cánh của quadcopter
        arm_length = scale
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)

        # Arm positions
        arms = [
            [arm_length, 0, 0],
            [-arm_length, 0, 0],
            [0, arm_length, 0],
            [0, -arm_length, 0]
        ]

        # Xoay và vẽ arms
        for arm in arms:
            rotated_x = arm[0] * cos_yaw - arm[1] * sin_yaw
            rotated_y = arm[0] * sin_yaw + arm[1] * cos_yaw

            self.ax.plot(
                [x, x + rotated_x],
                [y, y + rotated_y],
                [z, z],
                'b-',
                linewidth=3,
                alpha=0.8
            )

        # Vẽ propellers (các điểm tại đầu arms)
        for arm in arms:
            rotated_x = arm[0] * cos_yaw - arm[1] * sin_yaw
            rotated_y = arm[0] * sin_yaw + arm[1] * cos_yaw

            self.ax.scatter(
                x + rotated_x,
                y + rotated_y,
                z,
                c='black',
                marker='o',
                s=100
            )

        # Vẽ thân chính
        self.ax.scatter(x, y, z, c='blue', marker='o', s=150, edgecolors='black', linewidths=2)

    def draw_trajectory(self, trajectory, color='cyan', linewidth=2, label='Trajectory'):
        """
        Vẽ quỹ đạo đã bay

        Args:
            trajectory: List of positions [[x, y, z], ...]
        """
        if len(trajectory) < 2:
            return

        trajectory = np.array(trajectory)
        self.ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            trajectory[:, 2],
            color=color,
            linewidth=linewidth,
            alpha=0.7,
            label=label
        )

    def update_frame(self, position, orientation=None, trajectory=None):
        """Cập nhật frame với vị trí mới"""
        self.ax.clear()
        self.setup_plot()

        # Vẽ môi trường
        self.draw_obstacles()
        self.draw_waypoints()

        # Vẽ quỹ đạo
        if trajectory and len(trajectory) > 1:
            self.draw_trajectory(trajectory)

        # Vẽ drone
        self.draw_drone(position, orientation)

        # Thêm thông tin
        current_wp = self.environment.get_current_waypoint()
        if current_wp is not None:
            distance = np.linalg.norm(position - current_wp.position)
            info_text = f'Current WP: {self.environment.current_waypoint_index + 1}/{len(self.environment.waypoints)}\n'
            info_text += f'Distance: {distance:.2f}m\n'
            info_text += f'Position: [{position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}]'

            self.ax.text2D(
                0.02, 0.98,
                info_text,
                transform=self.ax.transAxes,
                fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
            )

        self.ax.legend(loc='upper right')

    def save_plot(self, filename='drone_simulation.png', dpi=300):
        """Lưu hình ảnh"""
        plt.savefig(filename, dpi=dpi, bbox_inches='tight')
        print(f"Đã lưu hình ảnh: {filename}")

    def show(self):
        """Hiển thị plot"""
        plt.show()


class RealtimeVisualizer:
    """Trực quan hóa real-time với animation"""

    def __init__(self, environment, figsize=(14, 10)):
        self.environment = environment
        self.fig = plt.figure(figsize=figsize)

        # Tạo 2 subplot: 3D view và time-series plots
        self.ax_3d = self.fig.add_subplot(121, projection='3d')
        self.ax_data = self.fig.add_subplot(122)

        self.trajectory = []
        self.time_data = []
        self.velocity_data = []
        self.altitude_data = []

        self.setup_plots()

    def setup_plots(self):
        """Thiết lập plots"""
        # 3D plot
        bounds = self.environment.bounds
        self.ax_3d.set_xlim(bounds[0])
        self.ax_3d.set_ylim(bounds[1])
        self.ax_3d.set_zlim(bounds[2])
        self.ax_3d.set_xlabel('X (m)')
        self.ax_3d.set_ylabel('Y (m)')
        self.ax_3d.set_zlabel('Z (m)')
        self.ax_3d.set_title('Drone Flight 3D View')
        self.ax_3d.grid(True, alpha=0.3)
        self.ax_3d.view_init(elev=20, azim=45)

        # Data plot
        self.ax_data.set_title('Flight Data')
        self.ax_data.set_xlabel('Time (s)')
        self.ax_data.set_ylabel('Value')
        self.ax_data.grid(True, alpha=0.3)

    def add_data_point(self, time, position, velocity):
        """Thêm điểm dữ liệu"""
        self.trajectory.append(position.copy())
        self.time_data.append(time)
        self.velocity_data.append(np.linalg.norm(velocity))
        self.altitude_data.append(position[2])

    def update(self, position, orientation, time, velocity):
        """Cập nhật visualization"""
        # Thêm data
        self.add_data_point(time, position, velocity)

        # Clear and redraw
        self.ax_3d.clear()
        self.ax_data.clear()
        self.setup_plots()

        # Draw 3D elements
        self._draw_3d_scene(position, orientation)

        # Draw data plots
        self._draw_data_plots()

        plt.tight_layout()
        plt.pause(0.001)

    def _draw_3d_scene(self, position, orientation):
        """Vẽ scene 3D"""
        # Obstacles
        for obs in self.environment.obstacles:
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            x = obs.center[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
            y = obs.center[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
            z = obs.center[2] + obs.radius * np.outer(np.ones(np.size(u)), np.cos(v))
            self.ax_3d.plot_surface(x, y, z, color='red', alpha=0.2)

        # Waypoints
        if self.environment.waypoints:
            wp_positions = np.array([wp.position for wp in self.environment.waypoints])
            self.ax_3d.scatter(
                wp_positions[:, 0],
                wp_positions[:, 1],
                wp_positions[:, 2],
                c='green',
                marker='*',
                s=200
            )

        # Trajectory
        if len(self.trajectory) > 1:
            traj = np.array(self.trajectory)
            self.ax_3d.plot(
                traj[:, 0],
                traj[:, 1],
                traj[:, 2],
                'cyan',
                linewidth=2,
                alpha=0.7
            )

        # Drone
        self.ax_3d.scatter(
            position[0],
            position[1],
            position[2],
            c='blue',
            marker='o',
            s=200
        )

    def _draw_data_plots(self):
        """Vẽ data plots"""
        if len(self.time_data) > 1:
            self.ax_data.plot(self.time_data, self.velocity_data, 'b-', label='Velocity (m/s)', linewidth=2)
            self.ax_data.plot(self.time_data, self.altitude_data, 'r-', label='Altitude (m)', linewidth=2)
            self.ax_data.legend()
            self.ax_data.set_xlim(0, max(self.time_data))

    def show(self):
        """Hiển thị"""
        plt.show()


def plot_simulation_summary(
    trajectory: List[np.ndarray],
    waypoints: List[np.ndarray],
    obstacles: List,
    time_data: List[float],
    velocity_data: List[np.ndarray],
    save_path: Optional[str] = None
):
    """
    Vẽ tổng kết mô phỏng với nhiều subplot

    Args:
        trajectory: Danh sách vị trí
        waypoints: Danh sách waypoints
        obstacles: Danh sách chướng ngại vật
        time_data: Dữ liệu thời gian
        velocity_data: Dữ liệu vận tốc
        save_path: Đường dẫn lưu file
    """
    fig = plt.figure(figsize=(16, 10))

    # 1. 3D Trajectory
    ax1 = fig.add_subplot(221, projection='3d')
    trajectory = np.array(trajectory)
    ax1.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 'b-', linewidth=2, label='Trajectory')

    # Waypoints
    if waypoints:
        waypoints = np.array(waypoints)
        ax1.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                   c='green', marker='*', s=200, label='Waypoints')

    # Obstacles
    for obs_center, obs_radius in obstacles:
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = obs_center[0] + obs_radius * np.outer(np.cos(u), np.sin(v))
        y = obs_center[1] + obs_radius * np.outer(np.sin(u), np.sin(v))
        z = obs_center[2] + obs_radius * np.outer(np.ones(np.size(u)), np.cos(v))
        ax1.plot_surface(x, y, z, color='red', alpha=0.2)

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D Trajectory')
    ax1.legend()

    # 2. XY Trajectory (Top view)
    ax2 = fig.add_subplot(222)
    ax2.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=2)
    ax2.scatter(trajectory[0, 0], trajectory[0, 1], c='green', s=100, label='Start', marker='o')
    ax2.scatter(trajectory[-1, 0], trajectory[-1, 1], c='red', s=100, label='End', marker='x')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Top View (XY Plane)')
    ax2.grid(True)
    ax2.legend()

    # 3. Velocity over time
    ax3 = fig.add_subplot(223)
    velocity_magnitude = [np.linalg.norm(v) for v in velocity_data]
    ax3.plot(time_data, velocity_magnitude, 'b-', linewidth=2)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Velocity (m/s)')
    ax3.set_title('Velocity Profile')
    ax3.grid(True)

    # 4. Altitude over time
    ax4 = fig.add_subplot(224)
    ax4.plot(time_data, trajectory[:, 2], 'r-', linewidth=2)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Altitude (m)')
    ax4.set_title('Altitude Profile')
    ax4.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Đã lưu tổng kết: {save_path}")

    plt.show()
