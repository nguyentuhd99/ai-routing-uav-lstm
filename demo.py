"""
Demo chương trình mô phỏng bay drone
Ví dụ sử dụng các tính năng khác nhau của simulator
"""

import numpy as np
from simulator import DroneSimulator


def demo_basic():
    """Demo bay đơn giản"""
    print("\n" + "="*60)
    print("DEMO 1: BAY ĐƠN GIẢN")
    print("="*60)

    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=False,  # Không dùng potential field
        visualize=True,
        realtime_viz=False
    )

    sim.setup_scenario('basic')
    success = sim.run(max_time=30.0)
    sim.visualize_results(save_path='demo_basic.png')

    return success


def demo_obstacles():
    """Demo tránh chướng ngại vật"""
    print("\n" + "="*60)
    print("DEMO 2: TRÁNH CHƯỚNG NGẠI VẬT")
    print("="*60)

    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=True,  # Bật potential field
        visualize=True,
        realtime_viz=False
    )

    sim.setup_scenario('obstacles')
    success = sim.run(max_time=40.0)
    sim.visualize_results(save_path='demo_obstacles.png')

    return success


def demo_complex():
    """Demo đường bay phức tạp"""
    print("\n" + "="*60)
    print("DEMO 3: ĐƯỜNG BAY PHỨC TẠP")
    print("="*60)

    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=True,
        visualize=True,
        realtime_viz=False
    )

    sim.setup_scenario('complex')
    success = sim.run(max_time=60.0)
    sim.visualize_results(save_path='demo_complex.png')

    return success


def demo_custom():
    """Demo kịch bản tùy chỉnh"""
    print("\n" + "="*60)
    print("DEMO 4: KỊCH BẢN TÙY CHỈNH")
    print("="*60)

    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=True,
        visualize=True,
        realtime_viz=False
    )

    # Tùy chỉnh hoàn toàn
    start = np.array([-8.0, -8.0, 1.5])
    sim.drone.set_state(position=start)

    # Thêm waypoints
    waypoints = [
        start,
        np.array([-4.0, 0.0, 3.0]),
        np.array([0.0, 4.0, 5.0]),
        np.array([4.0, 8.0, 4.0]),
        np.array([8.0, 8.0, 2.0])
    ]

    for wp in waypoints:
        sim.environment.add_waypoint(wp, tolerance=0.8)

    # Thêm chướng ngại vật theo pattern
    obstacles = [
        (np.array([-2.0, 2.0, 2.5]), 1.0),
        (np.array([2.0, 6.0, 3.5]), 1.2),
        (np.array([6.0, 4.0, 3.0]), 0.9),
    ]

    for center, radius in obstacles:
        sim.environment.add_obstacle(center, radius)

    print(f"Đã tạo {len(waypoints)} waypoints và {len(obstacles)} chướng ngại vật")

    success = sim.run(max_time=60.0)
    sim.visualize_results(save_path='demo_custom.png')

    return success


def demo_realtime():
    """Demo visualization real-time"""
    print("\n" + "="*60)
    print("DEMO 5: VISUALIZATION REAL-TIME")
    print("="*60)
    print("Lưu ý: Cửa sổ visualization sẽ cập nhật real-time")

    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=True,
        visualize=True,
        realtime_viz=True  # Bật real-time visualization
    )

    sim.setup_scenario('obstacles')
    success = sim.run(max_time=30.0)

    return success


def demo_performance_test():
    """Test hiệu suất mô phỏng"""
    print("\n" + "="*60)
    print("DEMO 6: TEST HIỆU SUẤT")
    print("="*60)

    import time

    # Không visualize để test tốc độ
    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=True,
        visualize=False,  # Tắt visualization
        realtime_viz=False
    )

    sim.setup_scenario('complex')

    start_time = time.time()
    success = sim.run(max_time=60.0)
    end_time = time.time()

    real_time = end_time - start_time
    sim_time = sim.stats['total_time']
    speedup = sim_time / real_time

    print(f"\nKết quả hiệu suất:")
    print(f"  Thời gian mô phỏng: {sim_time:.2f}s")
    print(f"  Thời gian thực: {real_time:.2f}s")
    print(f"  Tốc độ: {speedup:.1f}x realtime")
    print(f"  Số bước: {len(sim.trajectory_history)}")

    return success


def demo_statistics():
    """Demo phân tích thống kê"""
    print("\n" + "="*60)
    print("DEMO 7: PHÂN TÍCH THỐNG KÊ")
    print("="*60)

    sim = DroneSimulator(
        dt=0.02,
        use_potential_field=True,
        visualize=False
    )

    sim.setup_scenario('complex')
    success = sim.run(max_time=60.0)

    # Phân tích thống kê
    trajectory = np.array(sim.trajectory_history)
    velocities = np.array(sim.velocity_history)

    # Tính toán
    total_distance = sim.stats['total_distance']
    avg_velocity = np.mean([np.linalg.norm(v) for v in velocities])
    max_velocity = np.max([np.linalg.norm(v) for v in velocities])
    avg_altitude = np.mean(trajectory[:, 2])
    max_altitude = np.max(trajectory[:, 2])

    print(f"\nThống kê chi tiết:")
    print(f"  Tổng quãng đường: {total_distance:.2f}m")
    print(f"  Vận tốc trung bình: {avg_velocity:.2f}m/s")
    print(f"  Vận tốc tối đa: {max_velocity:.2f}m/s")
    print(f"  Độ cao trung bình: {avg_altitude:.2f}m")
    print(f"  Độ cao tối đa: {max_altitude:.2f}m")
    print(f"  Waypoints hoàn thành: {sim.stats['waypoints_reached']}/{len(sim.environment.waypoints)}")
    print(f"  Thời gian bay: {sim.stats['total_time']:.2f}s")

    # Tính smoothness (độ mượt của đường bay)
    if len(trajectory) > 2:
        accelerations = []
        for i in range(1, len(velocities)):
            acc = np.linalg.norm(velocities[i] - velocities[i-1]) / sim.dt
            accelerations.append(acc)
        avg_acceleration = np.mean(accelerations)
        print(f"  Gia tốc trung bình: {avg_acceleration:.2f}m/s²")

    return success


def main():
    """Chạy tất cả các demo"""
    print("\n" + "="*70)
    print(" "*15 + "CHƯƠNG TRÌNH DEMO MÔ PHỎNG BAY DRONE")
    print("="*70)

    demos = {
        '1': ('Bay đơn giản', demo_basic),
        '2': ('Tránh chướng ngại vật', demo_obstacles),
        '3': ('Đường bay phức tạp', demo_complex),
        '4': ('Kịch bản tùy chỉnh', demo_custom),
        '5': ('Visualization real-time', demo_realtime),
        '6': ('Test hiệu suất', demo_performance_test),
        '7': ('Phân tích thống kê', demo_statistics),
        '8': ('Chạy tất cả (1-4)', None)
    }

    print("\nChọn demo:")
    for key, (name, _) in demos.items():
        print(f"{key}. {name}")

    choice = input("\nNhập lựa chọn (1-8) [mặc định: 1]: ").strip() or "1"

    if choice == '8':
        # Chạy tất cả demo từ 1-4
        results = []
        for i in range(1, 5):
            _, demo_func = demos[str(i)]
            success = demo_func()
            results.append(success)

        print("\n" + "="*60)
        print("TÓM TẮT KẾT QUẢ")
        print("="*60)
        for i, success in enumerate(results, 1):
            status = "✓ Thành công" if success else "✗ Thất bại"
            print(f"Demo {i}: {status}")

    elif choice in demos and demos[choice][1] is not None:
        _, demo_func = demos[choice]
        success = demo_func()

        print("\n" + "="*60)
        if success:
            print("✓ DEMO HOÀN THÀNH THÀNH CÔNG!")
        else:
            print("✗ Demo không hoàn thành nhiệm vụ")
        print("="*60)

    else:
        print("Lựa chọn không hợp lệ!")


if __name__ == "__main__":
    main()
