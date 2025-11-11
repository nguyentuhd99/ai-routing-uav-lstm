"""
Chương trình mô phỏng bay của máy bay không người lái (UAV/Drone)
Tích hợp: vật lý, môi trường, điều khiển, và trực quan hóa
"""

import numpy as np
from typing import Optional, Callable
import time

from drone_physics import DronePhysics, DroneState
from environment import Environment3D, ObstacleAvoidance
from visualization import DroneVisualizer, RealtimeVisualizer, plot_simulation_summary


class PIDController:
    """Bộ điều khiển PID cho drone"""

    def __init__(self, kp: float = 1.0, ki: float = 0.1, kd: float = 0.5):
        """
        Khởi tạo PID controller

        Args:
            kp: Hệ số tỉ lệ (Proportional)
            ki: Hệ số tích phân (Integral)
            kd: Hệ số vi phân (Derivative)
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.integral = np.zeros(3)
        self.previous_error = np.zeros(3)

    def compute(self, error: np.ndarray, dt: float) -> np.ndarray:
        """
        Tính toán tín hiệu điều khiển PID

        Args:
            error: Sai số [x, y, z]
            dt: Bước thời gian

        Returns:
            Tín hiệu điều khiển
        """
        # Proportional
        p_term = self.kp * error

        # Integral
        self.integral += error * dt
        i_term = self.ki * self.integral

        # Derivative
        derivative = (error - self.previous_error) / dt if dt > 0 else np.zeros(3)
        d_term = self.kd * derivative

        # Update
        self.previous_error = error.copy()

        return p_term + i_term + d_term

    def reset(self):
        """Reset bộ điều khiển"""
        self.integral = np.zeros(3)
        self.previous_error = np.zeros(3)


class DroneController:
    """Bộ điều khiển chuyển động cho drone"""

    def __init__(self, use_potential_field: bool = True):
        """
        Khởi tạo controller

        Args:
            use_potential_field: Sử dụng potential field để tránh chướng ngại vật
        """
        self.position_controller = PIDController(kp=1.5, ki=0.05, kd=0.8)
        self.velocity_controller = PIDController(kp=0.5, ki=0.02, kd=0.3)
        self.use_potential_field = use_potential_field

    def compute_control(
        self,
        current_position: np.ndarray,
        current_velocity: np.ndarray,
        target_position: np.ndarray,
        environment: Environment3D,
        dt: float
    ) -> np.ndarray:
        """
        Tính toán tín hiệu điều khiển

        Args:
            current_position: Vị trí hiện tại
            current_velocity: Vận tốc hiện tại
            target_position: Vị trí mục tiêu
            environment: Môi trường
            dt: Bước thời gian

        Returns:
            Control input [thrust, roll, pitch, yaw_rate]
        """
        # Sử dụng potential field nếu được bật
        if self.use_potential_field:
            force = ObstacleAvoidance.potential_field(
                current_position,
                target_position,
                environment.obstacles,
                k_att=1.0,
                k_rep=3.0,
                d0=2.5
            )
            # Chuyển force thành target velocity
            desired_velocity = force * 0.5  # Scale down
            desired_velocity = np.clip(desired_velocity, -3.0, 3.0)
        else:
            # Đơn giản: hướng thẳng về mục tiêu
            direction = target_position - current_position
            distance = np.linalg.norm(direction)

            if distance > 0.1:
                desired_velocity = (direction / distance) * min(2.0, distance)
            else:
                desired_velocity = np.zeros(3)

        # PID control cho velocity
        velocity_error = desired_velocity - current_velocity
        acceleration_command = self.velocity_controller.compute(velocity_error, dt)

        # Chuyển đổi acceleration command sang control input
        control_input = self._acceleration_to_control(
            acceleration_command,
            current_position,
            target_position
        )

        return control_input

    def _acceleration_to_control(
        self,
        acceleration: np.ndarray,
        current_pos: np.ndarray,
        target_pos: np.ndarray
    ) -> np.ndarray:
        """
        Chuyển đổi gia tốc mong muốn thành tín hiệu điều khiển

        Args:
            acceleration: Gia tốc mong muốn [ax, ay, az]
            current_pos: Vị trí hiện tại
            target_pos: Vị trí mục tiêu

        Returns:
            Control input [thrust, roll, pitch, yaw_rate]
        """
        # Thrust: dựa trên gia tốc theo trục z
        # Cần vượt qua trọng lực (9.81 m/s^2)
        g = 9.81
        thrust = (g + acceleration[2]) / 25.0  # Normalize to 0-1
        thrust = np.clip(thrust, 0.3, 1.0)

        # Roll/Pitch: dựa trên gia tốc ngang
        max_tilt = np.pi / 6  # 30 degrees
        pitch = -np.clip(acceleration[0] / 10.0, -max_tilt, max_tilt)
        roll = np.clip(acceleration[1] / 10.0, -max_tilt, max_tilt)

        # Yaw: hướng về mục tiêu
        direction = target_pos - current_pos
        target_yaw = np.arctan2(direction[1], direction[0])
        yaw_rate = np.clip(target_yaw * 0.5, -1.0, 1.0)

        return np.array([thrust, roll, pitch, yaw_rate])

    def reset(self):
        """Reset controllers"""
        self.position_controller.reset()
        self.velocity_controller.reset()


class DroneSimulator:
    """Mô phỏng bay drone tổng thể"""

    def __init__(
        self,
        dt: float = 0.02,  # 50 Hz update rate
        use_potential_field: bool = True,
        visualize: bool = True,
        realtime_viz: bool = False
    ):
        """
        Khởi tạo simulator

        Args:
            dt: Bước thời gian (s)
            use_potential_field: Sử dụng potential field
            visualize: Hiển thị visualization
            realtime_viz: Visualization real-time
        """
        self.dt = dt
        self.visualize = visualize
        self.realtime_viz = realtime_viz

        # Khởi tạo các thành phần
        self.drone = DronePhysics(mass=1.5, drag_coefficient=0.1)
        self.environment = Environment3D()
        self.controller = DroneController(use_potential_field=use_potential_field)

        # Visualization
        self.visualizer = None
        if visualize and not realtime_viz:
            self.visualizer = DroneVisualizer(self.environment)
        elif visualize and realtime_viz:
            self.visualizer = RealtimeVisualizer(self.environment)

        # Lịch sử
        self.trajectory_history = []
        self.velocity_history = []
        self.time_history = []
        self.control_history = []

        # Thống kê
        self.stats = {
            'mission_success': False,
            'collision': False,
            'out_of_bounds': False,
            'total_time': 0.0,
            'total_distance': 0.0,
            'waypoints_reached': 0
        }

    def setup_scenario(self, scenario: str = 'basic'):
        """
        Thiết lập kịch bản mô phỏng

        Args:
            scenario: 'basic', 'obstacles', 'complex', 'random'
        """
        if scenario == 'basic':
            # Kịch bản đơn giản: bay thẳng
            start = np.array([0.0, 0.0, 1.0])
            goal = np.array([8.0, 8.0, 5.0])

            self.drone.set_state(position=start)
            self.environment.add_waypoint(start)
            self.environment.add_waypoint(goal)

        elif scenario == 'obstacles':
            # Có chướng ngại vật
            start = np.array([-8.0, -8.0, 2.0])
            goal = np.array([8.0, 8.0, 5.0])

            self.drone.set_state(position=start)
            self.environment.add_waypoint(start)
            self.environment.add_waypoint(np.array([0.0, 0.0, 4.0]))
            self.environment.add_waypoint(goal)

            # Thêm chướng ngại vật
            self.environment.add_obstacle(np.array([0.0, 0.0, 3.0]), 1.5)
            self.environment.add_obstacle(np.array([4.0, 4.0, 3.0]), 1.0)
            self.environment.add_obstacle(np.array([-4.0, 4.0, 3.0]), 1.0)

        elif scenario == 'complex':
            # Kịch bản phức tạp với nhiều waypoints
            start = np.array([-8.0, -8.0, 1.0])
            goal = np.array([8.0, 8.0, 6.0])

            self.drone.set_state(position=start)

            waypoints = [
                start,
                np.array([-4.0, -4.0, 3.0]),
                np.array([0.0, 0.0, 5.0]),
                np.array([4.0, 4.0, 4.0]),
                goal
            ]

            for wp in waypoints:
                self.environment.add_waypoint(wp)

            # Nhiều chướng ngại vật
            obstacles = [
                (np.array([-2.0, -2.0, 2.0]), 1.0),
                (np.array([2.0, 2.0, 3.0]), 1.2),
                (np.array([0.0, 4.0, 3.5]), 0.8),
                (np.array([4.0, 0.0, 2.5]), 1.0),
                (np.array([-4.0, 2.0, 3.0]), 0.9),
            ]

            for center, radius in obstacles:
                self.environment.add_obstacle(center, radius)

        elif scenario == 'random':
            # Kịch bản ngẫu nhiên
            start = np.array([-8.0, -8.0, 2.0])
            goal = np.array([8.0, 8.0, 5.0])

            self.drone.set_state(position=start)
            self.environment.generate_waypoint_path(start, goal, num_waypoints=4)
            self.environment.generate_random_obstacles(num_obstacles=8, min_radius=0.5, max_radius=1.5)

        print(f"Kịch bản '{scenario}' đã được thiết lập")
        print(f"- Số waypoints: {len(self.environment.waypoints)}")
        print(f"- Số chướng ngại vật: {len(self.environment.obstacles)}")

    def run(self, max_time: float = 60.0, max_steps: Optional[int] = None) -> bool:
        """
        Chạy mô phỏng

        Args:
            max_time: Thời gian mô phỏng tối đa (s)
            max_steps: Số bước tối đa

        Returns:
            True nếu hoàn thành nhiệm vụ thành công
        """
        print("\n" + "="*60)
        print("BẮT ĐẦU MÔ PHỎNG BAY DRONE")
        print("="*60)

        current_time = 0.0
        step = 0
        max_steps = max_steps or int(max_time / self.dt)

        # Reset
        self.trajectory_history = [self.drone.state.position.copy()]
        self.velocity_history = [self.drone.state.velocity.copy()]
        self.time_history = [0.0]
        self.controller.reset()

        start_real_time = time.time()

        while current_time < max_time and step < max_steps:
            # Lấy waypoint hiện tại
            current_waypoint = self.environment.get_current_waypoint()

            if current_waypoint is None:
                # Hoàn thành tất cả waypoints
                self.stats['mission_success'] = True
                print("\n✓ Hoàn thành nhiệm vụ!")
                break

            # Tính toán điều khiển
            control_input = self.controller.compute_control(
                self.drone.state.position,
                self.drone.state.velocity,
                current_waypoint.position,
                self.environment,
                self.dt
            )

            # Cập nhật vật lý
            self.drone.update(control_input, self.dt)

            # Kiểm tra waypoint
            if self.environment.check_waypoint_reached(self.drone.state.position):
                self.stats['waypoints_reached'] += 1
                print(f"✓ Đã đến waypoint {self.stats['waypoints_reached']}")

            # Kiểm tra va chạm
            if self.environment.check_collision(self.drone.state.position):
                self.stats['collision'] = True
                print("\n✗ Va chạm với chướng ngại vật!")
                break

            # Kiểm tra ranh giới
            if not self.environment.check_bounds(self.drone.state.position):
                self.stats['out_of_bounds'] = True
                print("\n✗ Vượt ra ngoài ranh giới!")
                break

            # Lưu lịch sử
            self.trajectory_history.append(self.drone.state.position.copy())
            self.velocity_history.append(self.drone.state.velocity.copy())
            self.time_history.append(current_time)
            self.control_history.append(control_input.copy())

            # Visualization real-time
            if self.realtime_viz and self.visualizer and step % 5 == 0:
                self.visualizer.update(
                    self.drone.state.position,
                    self.drone.state.orientation,
                    current_time,
                    self.drone.state.velocity
                )

            # Cập nhật thời gian
            current_time += self.dt
            step += 1

            # In trạng thái định kỳ
            if step % 50 == 0:
                pos = self.drone.state.position
                vel_mag = np.linalg.norm(self.drone.state.velocity)
                wp_dist = np.linalg.norm(pos - current_waypoint.position)
                print(f"[{current_time:.1f}s] Pos: [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}], "
                      f"Vel: {vel_mag:.2f} m/s, WP dist: {wp_dist:.2f}m")

        # Thống kê cuối
        self.stats['total_time'] = current_time
        self.stats['total_distance'] = self._calculate_total_distance()

        elapsed_real_time = time.time() - start_real_time

        print("\n" + "="*60)
        print("KẾT QUẢ MÔ PHỎNG")
        print("="*60)
        print(f"Thời gian mô phỏng: {current_time:.2f}s")
        print(f"Thời gian thực: {elapsed_real_time:.2f}s")
        print(f"Tốc độ mô phỏng: {current_time/elapsed_real_time:.1f}x")
        print(f"Số bước: {step}")
        print(f"Waypoints đã đến: {self.stats['waypoints_reached']}/{len(self.environment.waypoints)}")
        print(f"Tổng quãng đường: {self.stats['total_distance']:.2f}m")
        print(f"Nhiệm vụ thành công: {'✓ Có' if self.stats['mission_success'] else '✗ Không'}")
        print(f"Va chạm: {'✗ Có' if self.stats['collision'] else '✓ Không'}")
        print(f"Vượt ranh giới: {'✗ Có' if self.stats['out_of_bounds'] else '✓ Không'}")
        print("="*60 + "\n")

        return self.stats['mission_success']

    def _calculate_total_distance(self) -> float:
        """Tính tổng quãng đường đã bay"""
        if len(self.trajectory_history) < 2:
            return 0.0

        total = 0.0
        for i in range(1, len(self.trajectory_history)):
            total += np.linalg.norm(
                self.trajectory_history[i] - self.trajectory_history[i-1]
            )
        return total

    def visualize_results(self, save_path: Optional[str] = None):
        """Hiển thị kết quả mô phỏng"""
        if not self.visualize:
            return

        if self.realtime_viz:
            # Đã hiển thị real-time rồi
            if self.visualizer:
                self.visualizer.show()
        else:
            # Hiển thị tổng kết
            if self.visualizer:
                self.visualizer.update_frame(
                    self.drone.state.position,
                    self.drone.state.orientation,
                    self.trajectory_history
                )

                if save_path:
                    self.visualizer.save_plot(save_path)

                self.visualizer.show()

        # Vẽ summary plot
        if len(self.trajectory_history) > 1:
            waypoint_positions = [wp.position for wp in self.environment.waypoints]
            plot_simulation_summary(
                self.trajectory_history,
                waypoint_positions,
                self.environment.get_obstacles_list(),
                self.time_history,
                self.velocity_history,
                save_path='simulation_summary.png' if save_path else None
            )


def main():
    """Hàm chính để chạy mô phỏng"""
    print("\n" + "="*60)
    print("CHƯƠNG TRÌNH MÔ PHỎNG BAY DRONE")
    print("="*60)
    print("\nChọn kịch bản:")
    print("1. Basic - Bay đơn giản không chướng ngại vật")
    print("2. Obstacles - Bay qua chướng ngại vật")
    print("3. Complex - Đường bay phức tạp với nhiều waypoints")
    print("4. Random - Kịch bản ngẫu nhiên")

    choice = input("\nNhập lựa chọn (1-4) [mặc định: 2]: ").strip() or "2"

    scenarios = {
        '1': 'basic',
        '2': 'obstacles',
        '3': 'complex',
        '4': 'random'
    }

    scenario = scenarios.get(choice, 'obstacles')

    # Tạo simulator
    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=True,
        visualize=True,
        realtime_viz=False  # Set True để xem real-time
    )

    # Thiết lập kịch bản
    sim.setup_scenario(scenario)

    # Chạy mô phỏng
    success = sim.run(max_time=60.0)

    # Hiển thị kết quả
    sim.visualize_results(save_path='drone_flight.png')


if __name__ == "__main__":
    main()
