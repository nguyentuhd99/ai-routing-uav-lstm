# Chương trình Mô phỏng Bay Máy Bay Không Người Lái (UAV/Drone)

Dự án mô phỏng bay của drone/UAV với vật lý chân thực, tránh chướng ngại vật, và điều khiển tự động.

## 🚁 Tính năng

- **Mô phỏng vật lý chân thực**: Động học và động lực học của quadcopter
- **Môi trường 3D**: Không gian bay với ranh giới và chướng ngại vật
- **Tránh chướng ngại vật**: Sử dụng thuật toán Artificial Potential Field
- **Điều khiển PID**: Bộ điều khiển PID cho vị trí và vận tốc
- **Trực quan hóa 3D**: Hiển thị đường bay, chướng ngại vật, và waypoints
- **Nhiều kịch bản**: Basic, Obstacles, Complex, Random
- **Tích hợp LSTM**: Sẵn sàng để tích hợp dự đoán đường đi bằng LSTM

## 📁 Cấu trúc dự án

```
ai-routing-uav-lstm/
├── drone_physics.py      # Mô phỏng vật lý của drone
├── environment.py        # Môi trường 3D và chướng ngại vật
├── visualization.py      # Trực quan hóa 3D
├── simulator.py          # Chương trình mô phỏng chính
├── LSTM                  # Mô hình LSTM để dự đoán đường đi
├── requirements.txt      # Các thư viện cần thiết
└── README.md            # Tài liệu hướng dẫn
```

## 🔧 Cài đặt

### 1. Yêu cầu hệ thống

- Python 3.7 trở lên
- pip hoặc conda

### 2. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

Hoặc cài đặt thủ công:

```bash
pip install numpy matplotlib tensorflow
```

## 🚀 Sử dụng

### Chạy mô phỏng cơ bản

```bash
python simulator.py
```

Chương trình sẽ hỏi bạn chọn kịch bản:
1. **Basic** - Bay đơn giản không chướng ngại vật
2. **Obstacles** - Bay qua chướng ngại vật
3. **Complex** - Đường bay phức tạp với nhiều waypoints
4. **Random** - Kịch bản ngẫu nhiên

### Sử dụng trong code Python

```python
from simulator import DroneSimulator

# Tạo simulator
sim = DroneSimulator(
    dt=0.02,                    # Bước thời gian 20ms (50Hz)
    use_potential_field=True,   # Dùng potential field tránh chướng ngại vật
    visualize=True,             # Hiển thị visualization
    realtime_viz=False          # Visualization real-time
)

# Thiết lập kịch bản
sim.setup_scenario('obstacles')  # Chọn: 'basic', 'obstacles', 'complex', 'random'

# Chạy mô phỏng
success = sim.run(max_time=60.0)

# Hiển thị kết quả
sim.visualize_results(save_path='drone_flight.png')
```

### Tùy chỉnh kịch bản

```python
from simulator import DroneSimulator
import numpy as np

sim = DroneSimulator()

# Thiết lập vị trí bắt đầu
start_pos = np.array([0.0, 0.0, 1.0])
sim.drone.set_state(position=start_pos)

# Thêm waypoints
sim.environment.add_waypoint(np.array([0.0, 0.0, 1.0]))
sim.environment.add_waypoint(np.array([5.0, 5.0, 3.0]))
sim.environment.add_waypoint(np.array([10.0, 10.0, 5.0]))

# Thêm chướng ngại vật (center, radius)
sim.environment.add_obstacle(np.array([5.0, 5.0, 2.0]), radius=1.0)
sim.environment.add_obstacle(np.array([7.0, 7.0, 4.0]), radius=0.8)

# Chạy mô phỏng
sim.run(max_time=60.0)
sim.visualize_results()
```

## 📚 Các module chi tiết

### 1. drone_physics.py

Mô phỏng vật lý của drone:

```python
from drone_physics import DronePhysics
import numpy as np

# Khởi tạo drone
drone = DronePhysics(
    mass=1.5,              # Khối lượng (kg)
    drag_coefficient=0.1,  # Hệ số cản không khí
    max_thrust=25.0,       # Lực đẩy tối đa (N)
    max_tilt_angle=np.pi/6 # Góc nghiêng tối đa (30 độ)
)

# Thiết lập trạng thái ban đầu
drone.set_state(
    position=np.array([0, 0, 1]),
    velocity=np.array([0, 0, 0])
)

# Điều khiển: [thrust, roll, pitch, yaw_rate]
control = np.array([0.6, 0.1, 0.0, 0.0])

# Cập nhật vật lý
dt = 0.02  # 20ms
drone.update(control, dt)

# Lấy trạng thái
position = drone.state.position
velocity = drone.state.velocity
```

### 2. environment.py

Quản lý môi trường 3D:

```python
from environment import Environment3D
import numpy as np

# Tạo môi trường
env = Environment3D(
    bounds=(
        (-10, 10),  # x: -10m đến 10m
        (-10, 10),  # y: -10m đến 10m
        (0, 20)     # z: 0m đến 20m
    )
)

# Thêm chướng ngại vật
env.add_obstacle(
    center=np.array([5.0, 5.0, 3.0]),
    radius=1.5
)

# Thêm waypoints
env.add_waypoint(np.array([0, 0, 1]))
env.add_waypoint(np.array([10, 10, 5]))

# Kiểm tra va chạm
position = np.array([5.0, 5.0, 3.0])
is_collision = env.check_collision(position)

# Kiểm tra đến waypoint
is_reached = env.check_waypoint_reached(position)
```

### 3. visualization.py

Trực quan hóa 3D:

```python
from visualization import DroneVisualizer
from environment import Environment3D

env = Environment3D()
# ... thiết lập môi trường ...

# Tạo visualizer
viz = DroneVisualizer(env)

# Vẽ frame
viz.draw_obstacles()
viz.draw_waypoints()
viz.draw_drone(position, orientation)
viz.draw_trajectory(trajectory_list)

# Hiển thị
viz.show()

# Lưu hình
viz.save_plot('output.png')
```

## 🎮 Bộ điều khiển

### PID Controller

Bộ điều khiển PID được sử dụng cho:
- Điều khiển vị trí (Position control)
- Điều khiển vận tốc (Velocity control)

Các tham số PID:
- `kp`: Hệ số tỉ lệ (Proportional) - phản ứng với sai số hiện tại
- `ki`: Hệ số tích phân (Integral) - loại bỏ sai số tích lũy
- `kd`: Hệ số vi phân (Derivative) - giảm dao động

### Artificial Potential Field

Thuật toán tránh chướng ngại vật:
- **Lực hút**: Kéo drone về mục tiêu
- **Lực đẩy**: Đẩy drone ra khỏi chướng ngại vật
- Tự động cân bằng giữa đến mục tiêu và tránh va chạm

## 📊 Kết quả mô phỏng

Sau khi chạy, chương trình sẽ hiển thị:

1. **Console output**:
   - Thời gian mô phỏng
   - Số waypoints đã đến
   - Tổng quãng đường
   - Trạng thái nhiệm vụ (thành công/thất bại)

2. **Visualization 3D**:
   - Đường bay (trajectory)
   - Vị trí drone
   - Chướng ngại vật (màu đỏ)
   - Waypoints (ngôi sao xanh)

3. **Summary plots**:
   - 3D trajectory
   - Top view (XY plane)
   - Velocity profile
   - Altitude profile

## 🔬 Tích hợp LSTM

File `LSTM` chứa mô hình LSTM cơ bản để dự đoán vị trí tiếp theo của UAV.

### Huấn luyện LSTM

```bash
python LSTM
```

### Sử dụng LSTM trong mô phỏng

```python
from tensorflow.keras.models import load_model
import numpy as np

# Load mô hình đã huấn luyện
model = load_model('lstm_model.h5')

# Chuẩn bị dữ liệu: 10 bước thời gian gần nhất
# shape: (1, 10, 3) - 1 sample, 10 timesteps, 3 features (x, y, z)
recent_positions = np.array(trajectory_history[-10:])
input_data = recent_positions.reshape(1, 10, 3)

# Dự đoán vị trí tiếp theo
next_position = model.predict(input_data)
print(f"Vị trí dự đoán: {next_position}")
```

## 🛠️ Tùy chỉnh nâng cao

### Thay đổi thông số vật lý

```python
drone = DronePhysics(
    mass=2.0,              # Drone nặng hơn
    drag_coefficient=0.15, # Cản không khí lớn hơn
    max_thrust=30.0,       # Lực đẩy mạnh hơn
    max_tilt_angle=np.pi/4 # Góc nghiêng tối đa 45 độ
)
```

### Tùy chỉnh PID

```python
from simulator import PIDController

position_pid = PIDController(
    kp=2.0,  # Phản ứng nhanh hơn
    ki=0.1,  # Tích phân cao hơn
    kd=1.0   # Giảm dao động mạnh hơn
)
```

### Tùy chỉnh Potential Field

```python
from environment import ObstacleAvoidance

force = ObstacleAvoidance.potential_field(
    position=current_pos,
    goal=target_pos,
    obstacles=obstacles,
    k_att=2.0,  # Lực hút mạnh hơn
    k_rep=10.0, # Lực đẩy mạnh hơn
    d0=5.0      # Khoảng cách ảnh hưởng lớn hơn
)
```

## 📝 Ví dụ hoàn chỉnh

```python
from simulator import DroneSimulator
import numpy as np

# Tạo simulator với visualization real-time
sim = DroneSimulator(
    dt=0.02,
    use_potential_field=True,
    visualize=True,
    realtime_viz=True  # Xem real-time
)

# Thiết lập kịch bản phức tạp
sim.setup_scenario('complex')

# Hoặc tùy chỉnh hoàn toàn
sim.drone.set_state(position=np.array([-5, -5, 1]))
sim.environment.add_waypoint(np.array([-5, -5, 1]))
sim.environment.add_waypoint(np.array([0, 0, 3]))
sim.environment.add_waypoint(np.array([5, 5, 5]))
sim.environment.add_obstacle(np.array([0, 0, 2]), 1.0)
sim.environment.add_obstacle(np.array([3, 3, 4]), 0.8)

# Chạy mô phỏng
success = sim.run(max_time=60.0)

# Lưu kết quả
sim.visualize_results(save_path='my_simulation.png')

# Truy cập dữ liệu
print(f"Trajectory points: {len(sim.trajectory_history)}")
print(f"Total distance: {sim.stats['total_distance']:.2f}m")
print(f"Mission success: {sim.stats['mission_success']}")
```

## 🐛 Xử lý lỗi thường gặp

### Lỗi import matplotlib
```bash
pip install --upgrade matplotlib
```

### Lỗi tensorflow
```bash
pip install tensorflow==2.13.0
```

### Drone không di chuyển
- Kiểm tra thrust đủ lớn (> 0.3)
- Kiểm tra waypoints đã được thêm chưa
- Kiểm tra vị trí bắt đầu trong bounds

### Va chạm liên tục
- Giảm số lượng chướng ngại vật
- Tăng `k_rep` trong potential field
- Tăng `d0` (khoảng cách ảnh hưởng)

## 📄 Giấy phép

Dự án mở cho mục đích học tập và nghiên cứu.

## 👥 Đóng góp

Mọi đóng góp đều được hoan nghênh! Vui lòng tạo pull request hoặc báo cáo issues.

## 📧 Liên hệ

Nếu có câu hỏi hoặc góp ý, vui lòng tạo issue trong repository.

---

**Chúc bạn mô phỏng thành công! 🚁**
