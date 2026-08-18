
import pygame
import numpy as np
import math
import sys
from pygame.locals import *
from scipy.spatial import ConvexHull  # 添加凸包计算

# Initialize pygame
pygame.init()

# Screen dimensions
WIDTH, HEIGHT = 1000, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
# pygame.display.set_caption("3D Sphere Charge Simulation")
pygame.display.set_caption("球面点电荷分布模拟")

# Color definitions
BACKGROUND = (15, 25, 45)
PANEL_COLOR = (30, 45, 70)
TEXT_COLOR = (220, 230, 255)
ACCENT_COLOR = (70, 130, 180)
HIGHLIGHT_COLOR = (255, 215, 80)
POLYHEDRON_COLOR = (180, 180, 255, 100)  # 添加多面体颜色
CHARGE_COLORS = [
    (255, 105, 97),  # Red
    (97, 168, 255),  # Blue
    (255, 179, 71),  # Orange
    (50, 205, 154),  # Green
    (186, 104, 200), # Purple
    (255, 223, 128), # Yellow
]
GRID_COLOR = (60, 100, 150, 100)
STABLE_COLOR = (100, 230, 100)  # Green for stable state
GRAPH_COLOR = (70, 130, 180)    # 图表颜色
GRAPH_LINE_COLOR = (255, 215, 80)  # 图表线条颜色

# Load fonts
try:
    # Try to load Noto fonts if available
    font_small = pygame.font.SysFont("notosanscjksc", 20)
    font_medium = pygame.font.SysFont("notosanscjksc", 24)
    font_title = pygame.font.SysFont("notosanscjksc", 30, bold=True)
except:
    # Fallback to default fonts
    font_small = pygame.font.SysFont(None, 20)
    font_medium = pygame.font.SysFont(None, 24)
    font_title = pygame.font.SysFont(None, 36, bold=True)

# Physics parameters
class Charge:
    def __init__(self, position, charge=1.0):
        self.position = np.array(position, dtype=float)
        self.velocity = np.array([0.0, 0.0, 0.0])
        self.charge = charge
        # self.color = CHARGE_COLORS[np.random.randint(len(CHARGE_COLORS))]
        self.color = (np.random.randint(30, 256, size=3))
        self.trail = []
        self.max_trail = 20
        self.mass = 0.01

    def update_position(self, dt):
        # Update position and keep trail
        self.velocity *= 0.992  # Velocity damping
        self.position += self.velocity * dt
        self.trail.append(self.position.copy())
        if len(self.trail) > self.max_trail:
            self.trail.pop(0)

    def reset_trail(self):
        self.trail = []

class Simulation:
    def __init__(self, num_charges=4, sphere_radius=150):
        self.num_charges = num_charges
        self.sphere_radius = sphere_radius
        self.charges = []
        self.time = 0
        self.damping = 0.99
        self.k = 1000.0  # Coulomb constant
        self.min_distance = 20
        self.initialize_charges()
        
        # View parameters
        self.rotation_x = 0
        self.rotation_y = 0
        self.rotation_z = 0
        self.rotation_speed = 0.01
        self.auto_rotate = True
        self.paused = False
        
        # Energy stabilization tracking
        self.stable = False
        self.energy_history = []
        self.iteration_history = []  # 存储迭代次数
        self.max_energy_history = 2000  # 增加历史记录长度用于图表显示
        
        # Sphere grid for visualization
        self.sphere_grid = self.create_sphere_grid(20, 20)
        
        # Convex hull for polyhedron
        self.hull = None
        self.hull_simplices = []  # Store convex hull simplices
        
        # 用于能量图表
        self.iteration_count = 0

    def create_sphere_grid(self, parallels, meridians):
        """Create a grid representation of the sphere"""
        grid_points = []
        
        # Parallels (latitude)
        for i in range(parallels):
            theta = np.pi * i / (parallels - 1)
            for j in range(meridians):
                phi = 2 * np.pi * j / (meridians - 1)
                x = self.sphere_radius * np.sin(theta) * np.cos(phi)
                z = self.sphere_radius * np.sin(theta) * np.sin(phi)
                y = self.sphere_radius * np.cos(theta)
                grid_points.append([x, y, z])
        
        # Create line segments
        segments = []
        
        # Meridians (longitude)
        for j in range(meridians - 1):
            for i in range(parallels - 1):
                idx1 = i * meridians + j
                idx2 = i * meridians + j + 1
                segments.append((grid_points[idx1], grid_points[idx2]))
        
        # Parallels (latitude)
        for i in range(parallels - 1):
            for j in range(meridians):
                idx1 = i * meridians + j
                idx2 = (i + 1) * meridians + j
                segments.append((grid_points[idx1], grid_points[idx2]))
        
        return segments

    def initialize_charges(self):
        self.charges = []
        self.stable = False
        self.energy_history = []
        self.iteration_history = []
        self.hull = None
        self.hull_simplices = []
        self.iteration_count = 0
        
        # Generate random charges on sphere surface
        for i in range(self.num_charges):
            while True:
                # point 0 does not move
                if i == 0:
                    theta = np.pi / 2
                    phi = np.pi / 2
                else:
                    theta = np.random.uniform(0, np.pi)
                    phi = np.random.uniform(0, 2 * np.pi)
                x = self.sphere_radius * np.sin(theta) * np.cos(phi)
                y = self.sphere_radius * np.sin(theta) * np.sin(phi)
                z = self.sphere_radius * np.cos(theta)
                
                # Check minimum distance
                valid_position = True
                new_pos = np.array([x, y, z])
                for charge in self.charges:
                    dist = np.linalg.norm(new_pos - charge.position)
                    if dist < self.min_distance:
                        valid_position = False
                        break
                
                if valid_position:
                    self.charges.append(Charge(new_pos))
                    break

    def initialize_square_charges(self):
        """Initialize charges in a square configuration on the xy-plane"""
        self.charges = []
        self.stable = False
        self.energy_history = []
        self.iteration_history = []
        self.hull = None
        self.hull_simplices = []
        self.iteration_count = 0
        
        # Set n=4 for square configuration
        self.num_charges = 4
        
        # 第一个电荷固定，不加扰动
        self.charges.append(Charge(np.array([0, self.sphere_radius, 0])))

        # 其他电荷加扰动
        # 扰动大小，例如0.12倍的球半径
        disturbance = 0.12 * self.sphere_radius

        # 第二个电荷
        pos2 = np.array([self.sphere_radius, 0, 0]) + np.random.uniform(-disturbance, disturbance, 3)
        pos2 = pos2 / np.linalg.norm(pos2) * self.sphere_radius
        self.charges.append(Charge(pos2))

        # 第三个电荷
        pos3 = np.array([0, -self.sphere_radius, 0]) + np.random.uniform(-disturbance, disturbance, 3)
        pos3 = pos3 / np.linalg.norm(pos3) * self.sphere_radius
        self.charges.append(Charge(pos3))

        # 第四个电荷
        pos4 = np.array([-self.sphere_radius, 0, 0]) + np.random.uniform(-disturbance, disturbance, 3)
        pos4 = pos4 / np.linalg.norm(pos4) * self.sphere_radius
        self.charges.append(Charge(pos4))

    def initialize_square_pyramid_charges(self):
        """Initialize 4 charges in a square pyramid configuration (very close together on sphere surface)"""
        self.charges = []
        self.stable = False
        self.energy_history = []
        self.iteration_history = []
        self.hull = None
        self.hull_simplices = []
        self.iteration_count = 0
        
        # Set n=4 for square pyramid configuration
        self.num_charges = 4
        
        # 第一个电荷固定，不加扰动 (四方锥的顶点)
        self.charges.append(Charge(np.array([0, self.sphere_radius, 0])))

        # 其他三个电荷非常接近第一个电荷，形成一个小的正方形
        # 使用很小的角度偏移，使它们靠得很近
        small_angle = .5  # 很小的角度，使电荷靠得很近
        
        
        # 第二个电荷 - 稍微向右下方偏移
        pos2 = np.array([
            self.sphere_radius * np.sin(small_angle) * np.cos(0),
            self.sphere_radius * np.cos(small_angle),
            self.sphere_radius * np.sin(small_angle) * np.sin(0)
        ])
        pos2 = pos2 / np.linalg.norm(pos2) * self.sphere_radius
        self.charges.append(Charge(pos2))

        # 第三个电荷 - 稍微向左下方偏移
        pos3 = np.array([
            self.sphere_radius * np.sin(small_angle) * np.cos(np.pi/2),
            self.sphere_radius * np.cos(small_angle),
            self.sphere_radius * np.sin(small_angle) * np.sin(np.pi/2)
        ])
        pos3 = pos3 / np.linalg.norm(pos3) * self.sphere_radius
        self.charges.append(Charge(pos3))

        # 第四个电荷 - 稍微向右上方偏移
        pos4 = np.array([
            self.sphere_radius * np.sin(small_angle) * np.cos(np.pi),
            self.sphere_radius * np.cos(small_angle),
            self.sphere_radius * np.sin(small_angle) * np.sin(np.pi)
        ])
        pos4 = pos4 / np.linalg.norm(pos4) * self.sphere_radius
        self.charges.append(Charge(pos4))

    def calculate_forces(self):
        # Calculate Coulomb forces (REPULSIVE)
        for i, charge_i in enumerate(self.charges):
            total_force = np.array([0.0, 0.0, 0.0])
            
            for j, charge_j in enumerate(self.charges):
                if i == j:
                    continue
                
                # Calculate vector between charges
                r_vec = charge_j.position - charge_i.position
                distance = np.linalg.norm(r_vec)
                
                # Avoid too small distances
                if distance < self.min_distance:
                    distance = self.min_distance
                
                # Calculate Coulomb force (F = k * q1 * q2 / r^2) - REPULSIVE FORCE
                # For repulsive force, the direction should be AWAY from the other charge
                # So force vector should be in the direction from other charge to this charge
                force_magnitude = self.k * charge_i.charge * charge_j.charge / (distance ** 2)
                force_dir = r_vec / distance
                
                # Correct direction: repulsive force (away from the other charge)
                # This means the force on charge_i should be in the direction from charge_j to charge_i
                # Which is the opposite of r_vec (since r_vec = charge_j - charge_i)
                repulsive_force = force_magnitude * (-force_dir)
                
                total_force += repulsive_force
            
            # Calculate tangential component (perpendicular to radius)
            radial_dir = charge_i.position / np.linalg.norm(charge_i.position)
            radial_force = np.dot(total_force, radial_dir) * radial_dir
            tangential_force = total_force - radial_force
            
            # Update velocity (acceleration = F/m)
            charge_i.velocity += tangential_force / charge_i.mass

    def update(self, dt):
        if not self.paused and not self.stable:
            self.calculate_forces()
            
            # Update charge positions
            # point 0 does not move
            for charge in self.charges[1:]:
                charge.update_position(dt)
                
                # Constrain charges to sphere surface
                norm = np.linalg.norm(charge.position)
                if norm > 0:
                    charge.position = charge.position / norm * self.sphere_radius
            
            self.time += dt
            self.iteration_count += 1
            
            # Calculate convex hull if stable
        if self.stable and not len(self.hull_simplices):
            if self.num_charges >= 4:
                self.calculate_convex_hull()

    def calculate_convex_hull(self):
        """Calculate convex hull for the current charge positions"""
        try:
            # Extract positions
            points = np.array([charge.position for charge in self.charges])
            
            # Calculate convex hull
            hull = ConvexHull(points)
            self.hull_simplices = hull.simplices
        except Exception as e:
            print(f"Error calculating convex hull: {e}")
            self.hull_simplices = []

    def calculate_total_energy(self):
        total_energy = 0.0
        # Potential energy (for repulsive charges, this should be positive)
        for i in range(len(self.charges)):
            for j in range(i + 1, len(self.charges)):
                r = np.linalg.norm(self.charges[i].position - self.charges[j].position)
                if r < self.min_distance:
                    r = self.min_distance
                # For repulsive forces, potential energy is positive
                total_energy += self.k * self.charges[i].charge * self.charges[j].charge / r
        
        # # Kinetic energy
        # for charge in self.charges:
        #     total_energy += 0.5 * charge.mass * np.linalg.norm(charge.velocity) ** 2
                
        return total_energy

    def check_stability(self):
        """Check if the system has stabilized (energy not changing significantly)"""
        if len(self.energy_history) < 50:  # Need at least 50 samples
            return False
        
        # Get the last 50 energy values
        recent_energy = self.energy_history[-50:]
        
        # Calculate standard deviation
        std_energy = np.std(recent_energy)
        
        # If standard deviation is less than 0.0005, consider stable
        if std_energy < 0.0002:
            return True
        
        return False

    def rotate_point(self, point, angle_x, angle_y, angle_z):
        # Rotate around X axis
        y1 = point[1] * math.cos(angle_x) - point[2] * math.sin(angle_x)
        z1 = point[1] * math.sin(angle_x) + point[2] * math.cos(angle_x)
        
        # Rotate around Y axis
        x2 = point[0] * math.cos(angle_y) + z1 * math.sin(angle_y)
        z2 = -point[0] * math.sin(angle_y) + z1 * math.cos(angle_y)
        
        # Rotate around Z axis
        x3 = x2 * math.cos(angle_z) - y1 * math.sin(angle_z)
        y3 = x2 * math.sin(angle_z) + y1 * math.cos(angle_z)
        
        return np.array([x3, y3, z2])

    def project_to_2d(self, point):
        # Orthographic projection to 2D plane
        return point[0], point[1]

# Create simulation instance
sim = Simulation(num_charges=4)

# Button class
class Button:
    def __init__(self, x, y, width, height, text, color=PANEL_COLOR, hover_color=ACCENT_COLOR, text_color=TEXT_COLOR):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.color = color
        self.hover_color = hover_color
        self.text_color = text_color
        self.is_hovered = False

    def draw(self, surface):
        color = self.hover_color if self.is_hovered else self.color
        pygame.draw.rect(surface, color, self.rect, border_radius=8)
        pygame.draw.rect(surface, ACCENT_COLOR, self.rect, 2, border_radius=8)
        
        text_surf = font_medium.render(self.text, True, self.text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

    def check_hover(self, pos):
        self.is_hovered = self.rect.collidepoint(pos)
        return self.is_hovered

    def handle_event(self, event):
        if event.type == MOUSEBUTTONDOWN and event.button == 1:
            if self.is_hovered:
                return True
        return False

# Create buttons
pyramid_button = Button(WIDTH - 200, HEIGHT - 280, 160, 40, "紧密形模拟")
square_button = Button(WIDTH - 200, HEIGHT - 230, 160, 40, "正方形模拟")
pause_button = Button(WIDTH - 200, HEIGHT - 180, 160, 40, "暂停模拟")
reset_button = Button(WIDTH - 200, HEIGHT - 130, 160, 40, "重置模拟")
toggle_rotation_button = Button(WIDTH - 200, HEIGHT - 80, 160, 40, "暂停旋转")

# Input box class
class InputBox:
    def __init__(self, x, y, width, height, text='', default_text=''):
        self.rect = pygame.Rect(x, y, width, height)
        self.color = PANEL_COLOR
        self.text = text
        self.default_text = default_text
        self.txt_surface = font_medium.render(text, True, TEXT_COLOR)
        self.active = False

    def handle_event(self, event):
        if event.type == MOUSEBUTTONDOWN:
            # If clicked on input box
            if self.rect.collidepoint(event.pos):
                self.active = not self.active
            else:
                self.active = False
            # Change input box color
            self.color = ACCENT_COLOR if self.active else PANEL_COLOR
        if event.type == KEYDOWN:
            if self.active:
                if event.key == K_RETURN:
                    try:
                        value = int(self.text)
                        if 2 <= value <= 64:
                            return value
                    except:
                        pass
                    self.text = ''
                elif event.key == K_BACKSPACE:
                    self.text = self.text[:-1]
                else:
                    # Only allow digits
                    if event.unicode.isdigit():
                        self.text += event.unicode
                # Re-render text
                self.txt_surface = font_medium.render(self.text, True, TEXT_COLOR)
        return None

    def draw(self, screen):
        # Draw input box
        pygame.draw.rect(screen, self.color, self.rect, border_radius=5)
        pygame.draw.rect(screen, ACCENT_COLOR, self.rect, 2, border_radius=5)
        screen.blit(self.txt_surface, (self.rect.x + 10, self.rect.y + 8))
        
        # Draw default text (when no input)
        if not self.text and not self.active:
            default_surf = font_medium.render(self.default_text, True, (150, 160, 180))
            screen.blit(default_surf, (self.rect.x + 10, self.rect.y + 8))

# Create input boxes
charge_input = InputBox(190, 570, 100, 40, '', '(2-64)')

# 绘制能量变化曲线图（使用对数坐标）
def draw_energy_graph(surface, x, y, width, height):
    # 绘制图表背景
    pygame.draw.rect(surface, PANEL_COLOR, (x, y, width, height), border_radius=8)
    pygame.draw.rect(surface, ACCENT_COLOR, (x, y, width, height), 2, border_radius=8)
    
    # 如果没有能量数据，直接返回
    if len(sim.energy_history) < 2:
        # 绘制"暂无数据"提示
        no_data_text = font_medium.render("暂无数据", True, (150, 160, 180))
        surface.blit(no_data_text, (x + width//2 - 40, y + height//2 - 10))
        return
    
    # 计算能量范围
    min_energy = min(sim.energy_history)
    max_energy = max(sim.energy_history)
    energy_range = max_energy - min_energy
    
    # 如果能量范围太小，设置一个最小范围
    if energy_range < 0.001:
        energy_range = 0.001
        min_energy = max_energy - energy_range
    
    # 添加一些边距
    padding = energy_range * 0.1
    min_energy_display = min_energy - padding
    max_energy_display = max_energy + padding
    energy_range_display = max_energy_display - min_energy_display
    
    # 计算对数坐标
    # 使用对数坐标处理迭代次数
    log_iterations = []
    for i in range(len(sim.iteration_history)):
        # 避免log(0)，从1开始
        log_iterations.append(math.log10(sim.iteration_history[i] + 1))
    
    # 计算对数坐标的范围
    min_log_iter = min(log_iterations) if log_iterations else 0
    max_log_iter = max(log_iterations) if log_iterations else 1
    log_range = max_log_iter - min_log_iter
    
    # 如果对数范围太小，设置一个最小范围
    if log_range < 0.1:
        log_range = 0.1
        max_log_iter = min_log_iter + log_range
    
    # 计算坐标点
    points = []
    for i, (energy, log_iter) in enumerate(zip(sim.energy_history, log_iterations)):
        # 计算x坐标 (对数迭代次数)
        if log_range > 0:
            x_pos = x + ((log_iter - min_log_iter) / log_range) * (width - 20)
        else:
            x_pos = x
        
        # 计算y坐标 (能量值，从下到上增加)
        if energy_range_display > 0:
            y_pos = y + height - 10 - ((energy - min_energy_display) / energy_range_display) * (height - 20)
        else:
            y_pos = y + height // 2
            
        points.append((x_pos, y_pos))
    
    # 绘制能量曲线
    if len(points) > 1:
        pygame.draw.lines(surface, GRAPH_LINE_COLOR, False, points, 2)
    
    # 绘制当前能量点
    if points:
        last_point = points[-1]
        pygame.draw.circle(surface, HIGHLIGHT_COLOR, (int(last_point[0]), int(last_point[1])), 4)
    
    # 绘制坐标轴标签
    # Y轴标签 (能量)
    min_energy_text = font_small.render(f"{min_energy:.1f}", True, TEXT_COLOR)
    max_energy_text = font_small.render(f"{max_energy:.1f}", True, TEXT_COLOR)
    surface.blit(min_energy_text, (x + width, y + height - 20))
    surface.blit(max_energy_text, (x + width, y + 5))
        
    # X轴标签 (对数迭代次数)
    # 标记所有关键的对数点
    if log_iterations:
        # 确定当前对数范围的最小和最大整数幂
        min_power = int(math.floor(min_log_iter))
        max_power = int(math.ceil(max_log_iter))
        
        # 绘制所有在范围内的刻度线
        for power in range(min_power, max_power + 1):
            # 对于每个10的幂次，绘制主要刻度线和所有中间刻度线
            for m in range(1, 11):  # m=1,2,...,10 (10相当于下一个幂次的1)
                # 计算刻度线的位置：log10(m * 10^power) = power + log10(m)
                tick_log = power + math.log10(m)
                
                # 确保刻度线在当前显示范围内
                if tick_log >= min_log_iter and tick_log <= max_log_iter:
                    # 计算刻度线的x位置
                    tick_x_pos = x + ((tick_log - min_log_iter) / log_range) * (width - 20)
                    
                    # 判断是主要刻度线还是中间刻度线
                    if m == 1 or m == 10:
                        # 主要刻度线（10的幂次）- 完整高度线条
                        pygame.draw.line(surface, (100, 100, 100, 100), 
                                    (tick_x_pos, y + 5), (tick_x_pos, y + height - 10), 1)
                        
                        # 只在m=1时添加标签（避免重复）
                        if m == 1:
                            # 计算对应的实际数值
                            value = 10 ** power
                            # 格式化标签
                            if value < 1000:
                                label_text = font_small.render(f"{int(value)}", True, TEXT_COLOR)
                            elif value < 1000000:
                                label_text = font_small.render(f"{int(value/1000)}k", True, TEXT_COLOR)
                            else:
                                label_text = font_small.render(f"{int(value/1000000)}M", True, TEXT_COLOR)
                            surface.blit(label_text, (tick_x_pos - 15, y + height - 25))
                    else:
                        # 中间刻度线（2-9倍）- 较短线条
                        pygame.draw.line(surface, (80, 80, 80, 80), 
                                    (tick_x_pos, y + height - 20), 
                                    (tick_x_pos, y + height - 10), 1)
        
        # 迭代次数标签
    iter_text = font_small.render(f"迭代: {sim.iteration_count}", True, TEXT_COLOR)
    surface.blit(iter_text, (x + width - 80, y - 30))
    
    # 图表标题
    title_text = font_small.render("静电势能变化图", True, TEXT_COLOR)
    surface.blit(title_text, (x + 10, y - 30))

# Draw control panel
def draw_panel():
    # Left control panel
    pygame.draw.rect(screen, PANEL_COLOR, (20, 20, 320, HEIGHT - 40), border_radius=15)
    pygame.draw.rect(screen, ACCENT_COLOR, (20, 20, 320, HEIGHT - 40), 2, border_radius=15)
    
    # Title
    title = font_title.render("球面点电荷分布模拟", True, HIGHLIGHT_COLOR)
    screen.blit(title, (40, 40))
    
    # Subtitle
    subtitle = font_medium.render("库仑定律 & 能量最低", True, TEXT_COLOR)
    screen.blit(subtitle, (40, 85))
    
    # Separator line
    pygame.draw.line(screen, (60, 80, 120), (40, 130), (300, 130), 2)
    
    # 绘制能量变化曲线图
    draw_energy_graph(screen, 40, 190, 260, 170)
    
    # Energy information
    energy = sim.calculate_total_energy()
    energy_text = font_medium.render(f"总电势能：{energy:.3f}", True, TEXT_COLOR)
    screen.blit(energy_text, (40, 390))
    
    # Time information
    time_text = font_medium.render(f"模拟时间：{sim.time:.1f} s", True, TEXT_COLOR)
    screen.blit(time_text, (40, 430))
        
    # Draw simulation status
    if sim.paused:
        status_text = font_medium.render("模拟：暂停", True, (255, 100, 100))
    elif sim.stable:
        status_text = font_medium.render("系统：已达稳态", True, STABLE_COLOR)
    else:
        status_text = font_medium.render("模拟：运行中…", True, (100, 230, 100))
    screen.blit(status_text, (40, 470))

    # Draw convex hull status
    if sim.stable:
        if len(sim.hull_simplices):
            hull_text = font_medium.render("凸包：计算完成", True, (180, 180, 255))
        else:
            if sim.num_charges >= 4:
                hull_text = font_medium.render("凸包：计算中…", True, (255, 180, 100))
            else:
                hull_text = font_medium.render("凸包：无", True, (255, 180, 100))
        screen.blit(hull_text, (40, 510))

    # Charge count control
    charge_text = font_medium.render("电荷数量 (n)：", True, TEXT_COLOR)
    screen.blit(charge_text, (40, 570))
    
    # Input boxes
    charge_input.draw(screen)
    
    # Draw buttons
    pyramid_button.draw(screen)
    square_button.draw(screen)
    reset_button.draw(screen)
    toggle_rotation_button.draw(screen)
    pause_button.draw(screen)

# Draw proportional coordinate system
def draw_coordinate_system(center_x, center_y, zoom):
    axis_length = 100  # Fixed length in 3D space
    
    # Define axis endpoints in 3D space
    origin = np.array([0.0, 0.0, 0.0])
    x_axis_end = np.array([axis_length, 0.0, 0.0])
    y_axis_end = np.array([0.0, axis_length, 0.0])
    z_axis_end = np.array([0.0, 0.0, axis_length])
    
    # Apply the same rotation as charges
    rotated_origin = sim.rotate_point(origin, sim.rotation_x, sim.rotation_y, sim.rotation_z)
    rotated_x = sim.rotate_point(x_axis_end, sim.rotation_x, sim.rotation_y, sim.rotation_z)
    rotated_y = sim.rotate_point(y_axis_end, sim.rotation_x, sim.rotation_y, sim.rotation_z)
    rotated_z = sim.rotate_point(z_axis_end, sim.rotation_x, sim.rotation_y, sim.rotation_z)
    
    # Project to 2D
    orig_x, orig_y = sim.project_to_2d(rotated_origin)
    x_x, x_y = sim.project_to_2d(rotated_x)
    y_x, y_y = sim.project_to_2d(rotated_y)
    z_x, z_y = sim.project_to_2d(rotated_z)
    
    # Calculate screen positions with zoom
    screen_orig = (center_x + orig_x * zoom, center_y - orig_y * zoom)
    screen_x = (center_x + x_x * zoom, center_y - x_y * zoom)
    screen_y = (center_x + y_x * zoom, center_y - y_y * zoom)
    screen_z = (center_x + z_x * zoom, center_y - z_y * zoom)
    
    # Draw axes with proportional scaling
    # X-axis (red)
    pygame.draw.line(screen, (255, 60, 60), screen_orig, screen_x, 2)
    # Y-axis (green)
    pygame.draw.line(screen, (60, 220, 60), screen_orig, screen_y, 2)
    # Z-axis (blue)
    pygame.draw.line(screen, (60, 120, 255), screen_orig, screen_z, 2)
    
    # Draw axis arrows
    arrow_size = 6
    # X-axis arrow
    pygame.draw.polygon(screen, (255, 60, 60), [
        screen_x,
        (screen_x[0] - arrow_size, screen_x[1] - arrow_size),
        (screen_x[0] - arrow_size, screen_x[1] + arrow_size)
    ])
    # Y-axis arrow
    pygame.draw.polygon(screen, (60, 220, 60), [
        screen_y,
        (screen_y[0] - arrow_size, screen_y[1] - arrow_size),
        (screen_y[0] + arrow_size, screen_y[1] - arrow_size)
    ])
    # Z-axis arrow
    pygame.draw.polygon(screen, (60, 120, 255), [
        screen_z,
        (screen_z[0] - arrow_size, screen_z[1] - arrow_size),
        (screen_z[0] - arrow_size, screen_z[1] + arrow_size)
    ])
    
    # Draw axis labels
    x_label = font_small.render("X", True, (255, 100, 100))
    y_label = font_small.render("Y", True, (100, 230, 100))
    z_label = font_small.render("Z", True, (100, 150, 255))
    
    # Offset labels slightly from endpoints
    screen.blit(x_label, (screen_x[0] + 5, screen_x[1] - 15))
    screen.blit(y_label, (screen_y[0] - 15, screen_y[1] - 25))
    screen.blit(z_label, (screen_z[0] - 25, screen_z[1] + 5))

# Draw sphere grid
def draw_sphere_grid(center_x, center_y, zoom):
    for segment in sim.sphere_grid:
        p1, p2 = segment
        
        # Rotate and project both points
        rotated_p1 = sim.rotate_point(p1, sim.rotation_x, sim.rotation_y, sim.rotation_z)
        rotated_p2 = sim.rotate_point(p2, sim.rotation_x, sim.rotation_y, sim.rotation_z)
        
        x1, y1 = sim.project_to_2d(rotated_p1)
        x2, y2 = sim.project_to_2d(rotated_p2)
        
        screen_x1 = center_x + x1 * zoom
        screen_y1 = center_y - y1 * zoom
        screen_x2 = center_x + x2 * zoom
        screen_y2 = center_y - y2 * zoom
        
        pygame.draw.line(screen, GRID_COLOR, (screen_x1, screen_y1), (screen_x2, screen_y2), 1)

# Draw convex hull (polyhedron)
def draw_convex_hull(center_x, center_y, zoom):
    if not len(sim.hull_simplices):
        return
    
    # Draw each face of the convex hull
    for simplex in sim.hull_simplices:
        # Get the three points of the simplex (triangle face)
        points = []
        for idx in simplex:
            charge = sim.charges[idx]
            rotated_pos = sim.rotate_point(charge.position, sim.rotation_x, sim.rotation_y, sim.rotation_z)
            x, y = sim.project_to_2d(rotated_pos)
            screen_x = center_x + x * zoom
            screen_y = center_y - y * zoom
            points.append((screen_x, screen_y))
        
        # Draw the filled polygon (face)
        if len(points) >= 3:
            pygame.draw.polygon(screen, POLYHEDRON_COLOR, points)
    
    # Draw the edges of the convex hull
    for simplex in sim.hull_simplices:
        # Get the three points of the simplex
        for i in range(len(simplex)):
            idx1 = simplex[i]
            idx2 = simplex[(i + 1) % len(simplex)]
            
            charge1 = sim.charges[idx1]
            charge2 = sim.charges[idx2]
            
            # Rotate and project both points
            rotated_pos1 = sim.rotate_point(charge1.position, sim.rotation_x, sim.rotation_y, sim.rotation_z)
            rotated_pos2 = sim.rotate_point(charge2.position, sim.rotation_x, sim.rotation_y, sim.rotation_z)
            
            x1, y1 = sim.project_to_2d(rotated_pos1)
            x2, y2 = sim.project_to_2d(rotated_pos2)
            
            screen_x1 = center_x + x1 * zoom
            screen_y1 = center_y - y1 * zoom
            screen_x2 = center_x + x2 * zoom
            screen_y2 = center_y - y2 * zoom
            
            # Draw the edge
            pygame.draw.line(screen, (255, 255, 255), (screen_x1, screen_y1), (screen_x2, screen_y2), 2)

# Main loop
clock = pygame.time.Clock()
dragging = False
last_mouse_pos = (0, 0)
zoom = 1.0

running = True
while running:
    dt = 0.015
    mouse_pos = pygame.mouse.get_pos()
    
    # Event handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        
        # Handle input box events
        new_charges = charge_input.handle_event(event)
        if new_charges is not None:
            sim.num_charges = new_charges
            sim.initialize_charges()
            sim.time = 0
        
        # Handle button events
        pyramid_button.check_hover(mouse_pos)
        square_button.check_hover(mouse_pos)
        reset_button.check_hover(mouse_pos)
        toggle_rotation_button.check_hover(mouse_pos)
        pause_button.check_hover(mouse_pos)
        
        if pyramid_button.handle_event(event):
            sim.initialize_square_pyramid_charges()
            sim.time = 0
            
        if square_button.handle_event(event):
            sim.initialize_square_charges()
            sim.time = 0
        
        if reset_button.handle_event(event):
            sim.initialize_charges()
            sim.time = 0
        
        if toggle_rotation_button.handle_event(event):
            sim.auto_rotate = not sim.auto_rotate
            toggle_rotation_button.text = "暂停旋转" if sim.auto_rotate else "继续旋转"
        
        if pause_button.handle_event(event):
            sim.paused = not sim.paused
            pause_button.text = "继续模拟" if sim.paused else "暂停模拟"
        
        # Mouse drag rotation
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left button
                dragging = True
                last_mouse_pos = event.pos
            elif event.button == 4:  # Mouse wheel up
                zoom = min(2.0, zoom + 0.1)
            elif event.button == 5:  # Mouse wheel down
                zoom = max(0.5, zoom - 0.1)
                
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:  # Left button
                dragging = False
                
        elif event.type == pygame.MOUSEMOTION:
            if dragging:
                dx = event.pos[0] - last_mouse_pos[0]
                dy = event.pos[1] - last_mouse_pos[1]
                sim.rotation_y += dx * 0.01
                sim.rotation_x += dy * 0.01
                last_mouse_pos = event.pos
    
    # Auto rotation
    if sim.auto_rotate:
        sim.rotation_y += 0.002
    
    # Update simulation (only if not paused and not stable)
    sim.update(dt)
    
    # Track energy and check for stability
    if not sim.paused and not sim.stable:
        current_energy = sim.calculate_total_energy()
        sim.energy_history.append(current_energy)
        sim.iteration_history.append(sim.iteration_count)
    
    # Keep only the last N energy values
    if len(sim.energy_history) > sim.max_energy_history:
        sim.energy_history.pop(0)
        sim.iteration_history.pop(0)
    
    # Check for stability (if not already stable)
    if not sim.stable:
        sim.stable = sim.check_stability()
    
    # Drawing
    screen.fill(BACKGROUND)
    draw_panel()
    
    # Calculate display center
    center_x = 350 + (WIDTH - 350) // 2
    center_y = HEIGHT // 2
    
    # Draw 3D scene
    draw_sphere_grid(center_x, center_y, zoom)
    
    # Draw convex hull (polyhedron) if stable and calculated
    if sim.stable and len(sim.hull_simplices):
        draw_convex_hull(center_x, center_y, zoom)
    
    # Draw charges
    for charge in sim.charges:
        # Rotate point
        rotated_pos = sim.rotate_point(charge.position, sim.rotation_x, sim.rotation_y, sim.rotation_z)
        
        # Project to 2D
        x, y = sim.project_to_2d(rotated_pos)
        scaled_x = center_x + x * zoom
        scaled_y = center_y - y * zoom
        
        # Draw trail
        if len(charge.trail) > 1:
            for i in range(1, len(charge.trail)):
                prev_rotated = sim.rotate_point(charge.trail[i-1], sim.rotation_x, sim.rotation_y, sim.rotation_z)
                prev_x, prev_y = sim.project_to_2d(prev_rotated)
                prev_scaled_x = center_x + prev_x * zoom
                prev_scaled_y = center_y - prev_y * zoom
                
                current_rotated = sim.rotate_point(charge.trail[i], sim.rotation_x, sim.rotation_y, sim.rotation_z)
                current_x, current_y = sim.project_to_2d(current_rotated)
                current_scaled_x = center_x + current_x * zoom
                current_scaled_y = center_y - current_y * zoom
                
                # Fade trail over time
                alpha = int(255 * i / len(charge.trail))
                color = (charge.color[0], charge.color[1], charge.color[2], alpha)
                pygame.draw.line(screen, color, (prev_scaled_x, prev_scaled_y), 
                               (current_scaled_x, current_scaled_y), 2)
        
        # Draw charge
        radius = max(6, min(12, int(8 * charge.charge)))
        pygame.draw.circle(screen, charge.color, (int(scaled_x), int(scaled_y)), radius)
        pygame.draw.circle(screen, (255, 255, 255), (int(scaled_x), int(scaled_y)), radius, 1)
    
    # Draw proportional coordinate system
    draw_coordinate_system(center_x, center_y, zoom)
    
    # Draw zoom indicator
    zoom_text = font_small.render(f"缩放：{zoom:.1f} x", True, TEXT_COLOR)
    screen.blit(zoom_text, (center_x - 120, HEIGHT - 130))
    
    # Draw rotation indicator
    rot_text = font_small.render(f"旋转：X: {sim.rotation_x:.2f}, Y: {sim.rotation_y:.2f}", True, TEXT_COLOR)
    screen.blit(rot_text, (center_x - 120, HEIGHT - 100))
    
    # Draw instructions
    hint = font_small.render("点击拖动旋转 | 滚轮缩放", True, (180, 190, 220))
    screen.blit(hint, (center_x - 120, HEIGHT - 70))

    # Draw instructions
    author = font_small.render("赵泽恒 Ⓒ 2025 | 仅供教学使用", True, (180, 190, 220))
    screen.blit(author, (center_x - 150, HEIGHT - 40))
    
    
    # Draw stability indicator in 3D view
    if sim.stable:
        stable_text = font_title.render(f"已达稳态 (n = {sim.num_charges:d})", True, STABLE_COLOR)
        text_rect = stable_text.get_rect(center=(center_x, 50))
        pygame.draw.rect(screen, (0, 0, 0, 180), 
                       (text_rect.x - 10, text_rect.y - 5, text_rect.width + 20, text_rect.height + 10), 
                       border_radius=8)
        screen.blit(stable_text, text_rect)
    
    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()