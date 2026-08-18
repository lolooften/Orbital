import sys
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QGroupBox, QComboBox, QSlider, QLabel, QPushButton, 
                            QDoubleSpinBox, QGridLayout, QSplitter, QRadioButton, QButtonGroup,
                            QTextEdit, QCheckBox)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor

class OrbitalDataLoader:
    def __init__(self, data_file='orbital_data.npz'):
        """加载预计算的轨道数据"""
        print("加载轨道数据...")
        try:
            data = np.load(data_file)
            
            # 加载网格参数
            self.grid_density = int(data['grid_density'])
            self.radius = float(data['radius'])
            self.X = data['X']
            self.Y = data['Y']
            self.Z = data['Z']
            
            # 加载轨道数据
            self.orbitals = ['s', 'px', 'py', 'pz', 'dxy', 'dz2', 'dxz', 'dyz', 'dx2y2']
            self.orbital_data = {}
            
            for orbital in self.orbitals:
                self.orbital_data[orbital] = {
                    'probability': data[f'{orbital}_probability'],
                    'psi': data[f'{orbital}_psi']
                }
            
            print("轨道数据加载成功！")
            
        except FileNotFoundError:
            print(f"错误: 找不到数据文件 {data_file}")
            print("请先运行 precompute_orbitals.py 生成数据文件")
            sys.exit(1)
        except KeyError as e:
            print(f"错误: 数据文件格式不正确 - {e}")
            sys.exit(1)
    
    def get_orbital_value(self, orbital_type, display_mode):
        """获取指定轨道和显示模式的值"""
        if orbital_type in self.orbital_data:
            return self.orbital_data[orbital_type][display_mode]
        else:
            return np.zeros_like(self.X)
    
    def hybrid_orbital_value(self, orbitals, coefficients, display_mode):
        """计算杂化轨道的值"""
        hybrid = np.zeros_like(self.X)
        
        for i, orb in enumerate(orbitals):
            if orb != 'None' and coefficients[i] != 0 and orb in self.orbital_data:
                orbital_value = self.get_orbital_value(orb, display_mode)
                hybrid += coefficients[i] * orbital_value
        
        return hybrid


class OrbitalVisualizer(QMainWindow):
    def __init__(self):
        super().__init__()
        
        # 初始化数据加载器
        self.data_loader = OrbitalDataLoader()
        
        # 轨道类型选项
        self.orbitals = ['None', 's', 'px', 'py', 'pz', 'dxy', 'dz2', 'dxz', 'dyz', 'dx2y2']
        
        # 默认系数
        self.coefficients = [0.0] * 6
        self.selected_orbitals = ['None'] * 6
        
        # 模式：0-自由模式，1-组模式
        self.mode = 0
        self.current_hybrid_type = None  # 当前预设类型
        self.current_orbital_display = ""  # 当前显示的轨道信息
        self.display_mode = "psi"  # 默认显示波函数，可选概率密度 "probability" 或波函数 "psi"
        
        # 颜色模式：0-红蓝配色（单轨道模式），1-多颜色（轨道组模式）
        self.color_mode = 0
        
        # 杂化轨道复选框
        self.hybrid_checkboxes = {}  # 存储每种杂化类型的复选框
        
        # 设置UI
        self.initUI()
        self.plot_orbital()
        
        # 设置默认杂化轨道
        self.set_sp_hybrid()
    
    def initUI(self):
        """初始化用户界面"""
        self.setWindowTitle('杂化轨道可视化工具')
        self.setGeometry(100, 100, 1200, 800)
        
        # 主布局
        main_widget = QWidget()
        main_layout = QHBoxLayout(main_widget)
        
        # 左侧控制面板
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setAlignment(Qt.AlignTop)
        
        # 模式选择组
        mode_group = QGroupBox("模式选择")
        mode_layout = QHBoxLayout(mode_group)
        
        self.free_mode_radio = QRadioButton("单轨道模式")
        self.free_mode_radio.setChecked(True)
        self.free_mode_radio.toggled.connect(self.mode_changed)
        
        self.group_mode_radio = QRadioButton("轨道组模式")
        self.group_mode_radio.toggled.connect(self.mode_changed)
        
        mode_layout.addWidget(self.free_mode_radio)
        mode_layout.addWidget(self.group_mode_radio)
        
        # 轨道选择组
        orbital_group = QGroupBox("原子轨道选择与系数")
        orbital_layout = QGridLayout(orbital_group)
        
        self.orbital_combos = []
        self.coeff_sliders = []
        self.coeff_spinboxes = []
        
        for i in range(6):
            # 轨道选择框
            combo = QComboBox()
            combo.addItems(self.orbitals)
            combo.currentIndexChanged.connect(self.orbital_changed)
            self.orbital_combos.append(combo)
            
            # 系数滑块
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            slider.setValue(0)
            slider.setSingleStep(1)
            slider.valueChanged.connect(self.coeff_slider_changed)
            self.coeff_sliders.append(slider)
            
            # 系数输入框 (替换原来的QLabel)
            spinbox = QDoubleSpinBox()
            spinbox.setRange(-1.0, 1.0)
            spinbox.setValue(0.0)
            spinbox.setSingleStep(0.01)
            spinbox.setDecimals(2)
            spinbox.valueChanged.connect(self.coeff_spinbox_changed)
            self.coeff_spinboxes.append(spinbox)
            
            # 添加到布局
            orbital_layout.addWidget(QLabel(f"轨道 {i+1}:"), i, 0)
            orbital_layout.addWidget(combo, i, 1)
            orbital_layout.addWidget(slider, i, 2)
            orbital_layout.addWidget(spinbox, i, 3)
        
        # 预设杂化轨道按钮
        preset_group = QGroupBox("预设杂化轨道")
        preset_layout = QGridLayout(preset_group)
        
        sp_button = QPushButton("sp 杂化")
        sp_button.clicked.connect(self.set_sp_hybrid)
        
        sp2_button = QPushButton("sp² 杂化")
        sp2_button.clicked.connect(self.set_sp2_hybrid)
        
        sp3_button = QPushButton("sp³ 杂化")
        sp3_button.clicked.connect(self.set_sp3_hybrid)
        
        sp3d_button = QPushButton("sp³d 杂化")
        sp3d_button.clicked.connect(self.set_sp3d_hybrid)
        
        sp3d2_button = QPushButton("sp³d² 杂化")
        sp3d2_button.clicked.connect(self.set_sp3d2_hybrid)
        
        reset_button = QPushButton("重置")
        reset_button.clicked.connect(self.reset_orbitals)
        
        preset_layout.addWidget(sp_button, 0, 0)
        preset_layout.addWidget(sp2_button, 0, 1)
        preset_layout.addWidget(sp3_button, 1, 0)
        preset_layout.addWidget(sp3d_button, 1, 1)
        preset_layout.addWidget(sp3d2_button, 2, 0)
        preset_layout.addWidget(reset_button, 2, 1)
        
        # 杂化轨道选择组
        self.hybrid_selection_group = QGroupBox("杂化轨道选择")
        self.hybrid_selection_layout = QHBoxLayout(self.hybrid_selection_group)  # 改为水平布局
        self.hybrid_selection_group.setVisible(False)  # 初始隐藏
        
        # 原子轨道按钮组
        atomic_group = QGroupBox("原子轨道")
        atomic_layout = QGridLayout(atomic_group)
        
        # s轨道按钮
        s_button = QPushButton("s 轨道")
        s_button.clicked.connect(lambda: self.show_atomic_orbital('s'))
        atomic_layout.addWidget(s_button, 0, 0)
        
        # p轨道按钮
        px_button = QPushButton("px 轨道")
        px_button.clicked.connect(lambda: self.show_atomic_orbital('px'))
        atomic_layout.addWidget(px_button, 1, 0)
        
        py_button = QPushButton("py 轨道")
        py_button.clicked.connect(lambda: self.show_atomic_orbital('py'))
        atomic_layout.addWidget(py_button, 1, 1)
        
        pz_button = QPushButton("pz 轨道")
        pz_button.clicked.connect(lambda: self.show_atomic_orbital('pz'))
        atomic_layout.addWidget(pz_button, 1, 2)
        
        # d轨道按钮
        dxy_button = QPushButton("dxy 轨道")
        dxy_button.clicked.connect(lambda: self.show_atomic_orbital('dxy'))
        atomic_layout.addWidget(dxy_button, 2, 0)
        
        dyz_button = QPushButton("dyz 轨道")
        dyz_button.clicked.connect(lambda: self.show_atomic_orbital('dyz'))
        atomic_layout.addWidget(dyz_button, 2, 1)
        
        dxz_button = QPushButton("dxz 轨道")
        dxz_button.clicked.connect(lambda: self.show_atomic_orbital('dxz'))
        atomic_layout.addWidget(dxz_button, 2, 2)
        
        dx2y2_button = QPushButton("dx²-y² 轨道")
        dx2y2_button.clicked.connect(lambda: self.show_atomic_orbital('dx2y2'))
        atomic_layout.addWidget(dx2y2_button, 3, 0)
        
        dz2_button = QPushButton("dz² 轨道")
        dz2_button.clicked.connect(lambda: self.show_atomic_orbital('dz2'))
        atomic_layout.addWidget(dz2_button, 3, 1)
        
        # 显示设置组
        display_group = QGroupBox("显示设置")
        display_layout = QGridLayout(display_group)
        
        # 颜色模式选择
        color_mode_layout = QHBoxLayout()
        self.color_mode_checkbox = QCheckBox("使用多轨道颜色模式")
        self.color_mode_checkbox.stateChanged.connect(self.color_mode_changed)
        color_mode_layout.addWidget(self.color_mode_checkbox)
        display_layout.addWidget(QLabel("颜色模式:"), 0, 0)
        display_layout.addLayout(color_mode_layout, 0, 1)
        
        # 阈值设置
        threshold_layout = QHBoxLayout()
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(1, 100)  # 0.001-0.1放大1000倍
        self.threshold_slider.setValue(10)
        self.threshold_slider.valueChanged.connect(self.threshold_changed)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.001, 0.1)
        self.threshold_spin.setValue(0.01)
        self.threshold_spin.setSingleStep(0.001)
        self.threshold_spin.valueChanged.connect(self.threshold_spin_changed)
        threshold_layout.addWidget(self.threshold_slider)
        threshold_layout.addWidget(self.threshold_spin)
        display_layout.addWidget(QLabel("显示阈值:"), 1, 0)
        display_layout.addLayout(threshold_layout, 1, 1)
        
        # 不透明度设置
        alpha_layout = QHBoxLayout()
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 1000)  # 0.0-1.0放大1000倍
        self.alpha_slider.setValue(900)       # 默认0.90
        self.alpha_slider.valueChanged.connect(self.alpha_changed)
        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(0.0, 1.0)
        self.alpha_spin.setValue(0.90)
        self.alpha_spin.setSingleStep(0.001)
        self.alpha_spin.valueChanged.connect(self.alpha_spin_changed)
        alpha_layout.addWidget(self.alpha_slider)
        alpha_layout.addWidget(self.alpha_spin)
        display_layout.addWidget(QLabel("不透明度:"), 2, 0)
        display_layout.addLayout(alpha_layout, 2, 1)

        # 添加固定参数信息
        info_label = QLabel(f"固定参数: 网格密度={self.data_loader.grid_density}, 坐标范围=±{self.data_loader.radius}\n赵泽恒 Ⓒ 2025 | 仅供教学使用")
        info_label.setStyleSheet("QLabel { color: grey;}")
        display_layout.addWidget(info_label, 3, 0, 1, 2)
        
        
        # 添加到控制面板
        control_layout.addWidget(mode_group)
        control_layout.addWidget(orbital_group)
        control_layout.addWidget(preset_group)
        control_layout.addWidget(self.hybrid_selection_group)  # 添加杂化轨道选择组
        control_layout.addWidget(atomic_group)
        control_layout.addWidget(display_group)
        
        # 右侧可视化区域
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # 信息显示区域 - 移到右侧
        self.info_text = QTextEdit()
        self.info_text.setMaximumHeight(60)
        self.info_text.setReadOnly(True)
        self.info_text.setVisible(False)  # 初始状态下隐藏
        right_layout.addWidget(self.info_text)
        
        # 3D可视化区域
        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=30)
        right_layout.addWidget(self.view)
        
        # 添加到主布局
        main_layout.addWidget(control_panel)
        main_layout.addWidget(right_panel)
        main_layout.setStretchFactor(control_panel, 1)
        main_layout.setStretchFactor(right_panel, 2)
        
        self.setCentralWidget(main_widget)
    
    def color_mode_changed(self, state):
        """颜色模式改变时更新"""
        self.color_mode = 1 if state == Qt.Checked else 0
        self.plot_orbital()

    def create_hybrid_checkboxes(self, hybrid_type, count, labels=None):
        """为特定杂化类型创建复选框"""
        # 清除之前的复选框
        for i in reversed(range(self.hybrid_selection_layout.count())):
            widget = self.hybrid_selection_layout.itemAt(i).widget()
            if widget:
                widget.setParent(None)
        
        # 创建新的复选框
        checkboxes = []
        default_labels = [f"轨道 {i+1}" for i in range(count)]
        labels = labels or default_labels
        
        for i in range(count):
            checkbox = QCheckBox(labels[i])
            checkbox.setChecked(True)  # 默认选中
            checkbox.stateChanged.connect(self.hybrid_checkbox_changed)
            self.hybrid_selection_layout.addWidget(checkbox)
            checkboxes.append(checkbox)
        
        self.hybrid_checkboxes[hybrid_type] = checkboxes
        self.hybrid_selection_group.setTitle(f"{hybrid_type} 杂化轨道选择")
        
        # 只有在轨道组模式下才显示复选框
        if self.mode == 1:
            self.hybrid_selection_group.setVisible(True)
    
    def hybrid_checkbox_changed(self):
        """当杂化轨道复选框状态改变时更新图像"""
        if self.mode == 1 and self.current_hybrid_type:
            self.plot_orbital()
    
    def mode_changed(self):
        """模式改变时更新"""
        if self.free_mode_radio.isChecked():
            self.mode = 0  # 自由模式
            # 启用轨道和系数控件
            for combo in self.orbital_combos:
                combo.setEnabled(True)
            for slider in self.coeff_sliders:
                slider.setEnabled(True)
            for spinbox in self.coeff_spinboxes:
                spinbox.setEnabled(True)
            # 隐藏信息文本框和杂化轨道选择
            self.info_text.setVisible(False)
            self.hybrid_selection_group.setVisible(False)
        else:
            self.mode = 1  # 组模式
            # 禁用轨道和系数控件
            for combo in self.orbital_combos:
                combo.setEnabled(False)
            for slider in self.coeff_sliders:
                slider.setEnabled(False)
            for spinbox in self.coeff_spinboxes:
                spinbox.setEnabled(False)
            # 显示信息文本框
            self.info_text.setVisible(True)
            # 如果当前有杂化类型，显示对应的复选框
            if self.current_hybrid_type and self.current_hybrid_type in self.hybrid_checkboxes:
                self.hybrid_selection_group.setVisible(True)
        
        self.plot_orbital()
    
    def orbital_changed(self):
        """当轨道选择改变时更新"""
        for i, combo in enumerate(self.orbital_combos):
            self.selected_orbitals[i] = combo.currentText()
        self.plot_orbital()
    
    def coeff_slider_changed(self, value):
        """当系数滑块改变时更新"""
        sender = self.sender()
        for i, slider in enumerate(self.coeff_sliders):
            if slider == sender:
                coeff_value = value / 100.0
                self.coefficients[i] = coeff_value
                self.coeff_spinboxes[i].setValue(coeff_value)
                break
        self.plot_orbital()
    
    def coeff_spinbox_changed(self, value):
        """当系数输入框改变时更新"""
        sender = self.sender()
        for i, spinbox in enumerate(self.coeff_spinboxes):
            if spinbox == sender:
                self.coefficients[i] = value
                slider_value = int(value * 100)
                self.coeff_sliders[i].setValue(slider_value)
                break
        self.plot_orbital()
    
    def show_atomic_orbital(self, orbital_type):
        """显示单个原子轨道"""
        if self.mode != 1:
            # 如果不是组模式，切换到组模式
            self.group_mode_radio.setChecked(True)
        
        # 重置所有轨道
        self.reset_orbitals()
        
        # 设置当前显示的轨道
        self.current_orbital_display = orbital_type
        
        # 更新信息文本框
        orbital_names = {
            's': 's 轨道',
            'px': 'px 轨道',
            'py': 'py 轨道',
            'pz': 'pz 轨道',
            'dxy': 'dxy 轨道',
            'dyz': 'dyz 轨道',
            'dxz': 'dxz 轨道',
            'dx2y2': 'dx²-y² 轨道',
            'dz2': 'dz² 轨道'
        }
        self.info_text.setText(f"当前显示: {orbital_names.get(orbital_type, orbital_type)}")
        
        # 隐藏杂化轨道选择
        self.hybrid_selection_group.setVisible(False)
        
        # 绘制轨道
        self.plot_orbital()
    
    # 阈值设置相关方法
    def threshold_changed(self, value):
        """阈值滑块改变时更新"""
        threshold = value / 1000.0
        self.threshold_spin.setValue(threshold)
        self.plot_orbital()
    
    def threshold_spin_changed(self, value):
        """阈值输入框改变时更新"""
        slider_value = int(value * 1000)
        self.threshold_slider.setValue(slider_value)
        self.plot_orbital()
    
    # 不透明度设置相关方法
    def alpha_changed(self, value):
        """不透明度滑块改变时更新"""
        alpha = value / 1000.0
        self.alpha_spin.setValue(alpha)
        self.plot_orbital()
    
    def alpha_spin_changed(self, value):
        """不透明度输入框改变时更新"""
        slider_value = int(value * 1000)
        self.alpha_slider.setValue(slider_value)
        self.plot_orbital()
    
    def reset_orbitals(self):
        """重置所有轨道选择和系数"""
        for i in range(6):
            self.orbital_combos[i].setCurrentIndex(0)
            self.coeff_sliders[i].setValue(0)
            self.coeff_spinboxes[i].setValue(0.0)
            self.selected_orbitals[i] = 'None'
            self.coefficients[i] = 0.0
        
        self.current_hybrid_type = None
        self.current_orbital_display = ""
        self.hybrid_selection_group.setVisible(False)
        self.plot_orbital()
    
    def set_sp_hybrid(self):
        """设置sp杂化轨道"""
        self.reset_orbitals()
        
        # 如果是单轨道模式，直接设置轨道参数
        if self.mode == 0:
            self.orbital_combos[0].setCurrentText('s')
            self.coeff_spinboxes[0].setValue(0.707)
            
            self.orbital_combos[1].setCurrentText('px')
            self.coeff_spinboxes[1].setValue(0.707)
            
            # 更新内部状态
            for i in range(2):
                self.selected_orbitals[i] = self.orbital_combos[i].currentText()
                self.coefficients[i] = self.coeff_spinboxes[i].value()
            
            self.current_hybrid_type = "sp"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp 杂化轨道 (直线)")
        else:
            # 如果是组模式，创建复选框
            self.current_hybrid_type = "sp"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp 杂化轨道")
            
            # 创建sp杂化的复选框
            self.create_hybrid_checkboxes("sp", 2, ["-x 方向", "+x 方向"])
        
        self.plot_orbital()
    
    def set_sp2_hybrid(self):
        """设置sp²杂化轨道"""
        self.reset_orbitals()
        
        # 如果是单轨道模式，直接设置轨道参数
        if self.mode == 0:
            self.orbital_combos[0].setCurrentText('s')
            self.coeff_spinboxes[0].setValue(0.577)
            
            self.orbital_combos[1].setCurrentText('px')
            self.coeff_spinboxes[1].setValue(0.816)
            
            self.orbital_combos[2].setCurrentText('py')
            self.coeff_spinboxes[2].setValue(0.816)
            
            # 更新内部状态
            for i in range(3):
                self.selected_orbitals[i] = self.orbital_combos[i].currentText()
                self.coefficients[i] = self.coeff_spinboxes[i].value()
            
            self.current_hybrid_type = "sp2"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp² 杂化轨道 (三角形)")
        else:
            # 如果是组模式，创建复选框
            self.current_hybrid_type = "sp2"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp² 杂化轨道 (三角形)")
            
            # 创建sp2杂化的复选框
            self.create_hybrid_checkboxes("sp2", 3, ["sp² 轨道 1", "sp² 轨道 2", "sp² 轨道 3"])
        
        self.plot_orbital()
    
    def set_sp3_hybrid(self):
        """设置sp³杂化轨道"""
        self.reset_orbitals()
        
        # 如果是单轨道模式，直接设置轨道参数
        if self.mode == 0:
            # 四个杂化轨道
            for i in range(4):
                self.orbital_combos[i].setCurrentText(['s', 'px', 'py', 'pz'][i])
                self.coeff_spinboxes[i].setValue(0.5)
            
            # 更新内部状态
            for i in range(4):
                self.selected_orbitals[i] = self.orbital_combos[i].currentText()
                self.coefficients[i] = self.coeff_spinboxes[i].value()
            
            self.current_hybrid_type = "sp3"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp³ 杂化轨道 (四面体)")
        else:
            # 如果是组模式，创建复选框
            self.current_hybrid_type = "sp3"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp³ 杂化轨道 (四面体)")
            
            # 创建sp3杂化的复选框
            self.create_hybrid_checkboxes("sp3", 4, ["sp³ 轨道 1", "sp³ 轨道 2", "sp³ 轨道 3", "sp³ 轨道 4"])
        
        self.plot_orbital()
    
    def set_sp3d_hybrid(self):
        """设置sp³d杂化轨道（三角双锥）"""
        self.reset_orbitals()
        
        # 如果是单轨道模式，直接设置轨道参数
        if self.mode == 0:
            # 轴向轨道 (z方向)
            self.orbital_combos[0].setCurrentText('s')
            self.coeff_spinboxes[0].setValue(0.5)
            
            self.orbital_combos[1].setCurrentText('pz')
            self.coeff_spinboxes[1].setValue(0.866)
            
            self.orbital_combos[2].setCurrentText('dz2')
            self.coeff_spinboxes[2].setValue(0.5)

            # 更新内部状态
            for i in range(3):
                self.selected_orbitals[i] = self.orbital_combos[i].currentText()
                self.coefficients[i] = self.coeff_spinboxes[i].value()
            
            self.current_hybrid_type = "sp3d"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp³d 杂化轨道 (三角双锥)")
        else:
            # 如果是组模式，创建复选框
            self.current_hybrid_type = "sp3d"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp³d 杂化轨道 (三角双锥)")
            
            # 创建sp3d杂化的复选框
            self.create_hybrid_checkboxes("sp3d", 5, [
                "轴向轨道 1", "轴向轨道 2", "赤道轨道 1", "赤道轨道 2", "赤道轨道 3"
            ])
        
        self.plot_orbital()
    
    def set_sp3d2_hybrid(self):
        """设置sp³d²杂化轨道 (八面体)"""
        self.reset_orbitals()
        
        # 如果是单轨道模式，直接设置轨道参数
        if self.mode == 0:
            # 标准的sp3d2杂化轨道系数
            
            # 轨道1: 沿+x方向
            self.orbital_combos[0].setCurrentText('s')
            self.coeff_spinboxes[0].setValue(1/np.sqrt(6))  # ≈ 0.408
            
            self.orbital_combos[1].setCurrentText('px')
            self.coeff_spinboxes[1].setValue(1/np.sqrt(2))  # ≈ 0.707
            
            self.orbital_combos[2].setCurrentText('dx2y2')
            self.coeff_spinboxes[2].setValue(1/np.sqrt(3))  # ≈ 0.577
            
            # 更新内部状态
            for i in range(3):
                self.selected_orbitals[i] = self.orbital_combos[i].currentText()
                self.coefficients[i] = self.coeff_spinboxes[i].value()
            
            self.current_hybrid_type = "sp3d2"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp³d² 杂化轨道 (八面体)")
        else:
            # 如果是组模式，创建复选框
            self.current_hybrid_type = "sp3d2"
            self.current_orbital_display = ""
            self.info_text.setText("当前显示: sp³d² 杂化轨道 (八面体)")
            
            # 创建sp3d2杂化的复选框
            self.create_hybrid_checkboxes("sp3d2", 6, [
                "+x 方向", "-x 方向", "+y 方向", "-y 方向", "+z 方向", "-z 方向"
            ])
        
        self.plot_orbital()
    
    def plot_orbital(self):
        """计算并绘制杂化轨道"""
        # 清除之前的图形
        self.view.clear()
        
        # 获取参数
        grid_density = self.data_loader.grid_density
        radius = self.data_loader.radius
        threshold = self.threshold_spin.value()
        alpha = self.alpha_spin.value()
        
        # 计算点大小（基于网格密度和坐标范围）
        # 点大小 = 网格间距 = 2 * 半径 / (网格密度 - 1)
        point_size = 2 * radius / (grid_density - 1)
        
        # 组模式：显示多个杂化轨道或单个原子轨道
        if self.mode == 1:
            # 如果选择了单个原子轨道
            if self.current_orbital_display:
                # 从缓存数据获取轨道值
                orbital = self.data_loader.get_orbital_value(
                    self.current_orbital_display, 
                    self.display_mode
                )
                
                # 准备点云数据
                points = []
                colors = []
                
                # 遍历所有网格点
                for i in range(grid_density):
                    for j in range(grid_density):
                        for k in range(grid_density):
                            # 获取当前点的值
                            value = orbital[i, j, k]
                            abs_value = abs(value)
                            
                            # 忽略小于阈值的值
                            if abs_value < threshold:
                                continue
                            
                            # 计算点位置
                            x = self.data_loader.X[i, j, k]
                            y = self.data_loader.Y[i, j, k]
                            z = self.data_loader.Z[i, j, k]
                            
                            # 添加点
                            points.append([x, y, z])
                            
                            # 根据颜色模式设置颜色
                            if self.color_mode == 0:
                                # 红蓝配色
                                r, g, b = self.value_to_color(value)
                            else:
                                # 多颜色模式（使用固定红色）
                                r, g, b = 1.0, 0.0, 0.0
                            
                            # 根据值的大小调整不透明度
                            alpha_factor = min(1.0, 0.1 + 0.9 * (abs_value / 0.5)**0.5)
                            final_alpha = alpha * alpha_factor
                            colors.append([r, g, b, final_alpha])
                
                # 转换为numpy数组
                points = np.array(points, dtype=np.float32)
                colors = np.array(colors, dtype=np.float32)
                
                # 创建点云对象
                if len(points) > 0:
                    scatter = gl.GLScatterPlotItem(
                        pos=points,
                        color=colors,
                        size=point_size,
                        pxMode=False,
                        glOptions='additive'
                    )
                    self.view.addItem(scatter)
            
            # 显示预设杂化轨道组
            elif self.current_hybrid_type:
                # 定义正交杂化轨道组
                hybrid_groups = {
                    "sp": [
                        {'s': 0.707, 'px': 0.707},      # sp杂化轨道1
                        {'s': 0.707, 'px': -0.707}      # sp杂化轨道2
                    ],
                    "sp2": [
                        {'s': 0.577, 'px': 0.816},      # sp²杂化轨道1
                        {'s': 0.577, 'px': -0.408, 'py': 0.707},  # sp²杂化轨道2
                        {'s': 0.577, 'px': -0.408, 'py': -0.707}  # sp²杂化轨道3
                    ],
                    "sp3": [
                        {'s': 0.5, 'px': 0.5, 'py': 0.5, 'pz': 0.5},     # sp³杂化轨道1
                        {'s': 0.5, 'px': 0.5, 'py': -0.5, 'pz': -0.5},   # sp³杂化轨道2
                        {'s': 0.5, 'px': -0.5, 'py': 0.5, 'pz': -0.5},   # sp³杂化轨道3
                        {'s': 0.5, 'px': -0.5, 'py': -0.5, 'pz': 0.5}    # sp³杂化轨道4
                    ],
                    "sp3d": [
                        {'s': 0.5, 'pz': 0.866, 'dz2': 0.5},            # sp³d杂化轨道1 (轴向)
                        {'s': 0.5, 'pz': -0.866, 'dz2': 0.5},           # sp³d杂化轨道2 (轴向)
                        {'s': 0.577, 'px': 0.816, 'dz2': -0.289},       # sp³d杂化轨道3 (赤道)
                        {'s': 0.577, 'px': -0.408, 'py': 0.707, 'dz2': -0.289},  # sp³d杂化轨道4 (赤道)
                        {'s': 0.577, 'px': -0.408, 'py': -0.707, 'dz2': -0.289}  # sp³d杂化轨道5 (赤道)
                    ],
                    "sp3d2": [
                        {'s': 1/np.sqrt(6), 'px': 1/np.sqrt(2), 'dx2y2': 1/np.sqrt(3)},      # +x方向
                        {'s': 1/np.sqrt(6), 'px': -1/np.sqrt(2), 'dx2y2': 1/np.sqrt(3)},     # -x方向
                        {'s': 1/np.sqrt(6), 'py': 1/np.sqrt(2), 'dx2y2': -1/np.sqrt(3)},     # +y方向
                        {'s': 1/np.sqrt(6), 'py': -1/np.sqrt(2), 'dx2y2': -1/np.sqrt(3)},    # -y方向
                        {'s': 1/np.sqrt(6), 'pz': 1/np.sqrt(2), 'dz2': 1/np.sqrt(3)},        # +z方向
                        {'s': 1/np.sqrt(6), 'pz': -1/np.sqrt(2), 'dz2': 1/np.sqrt(3)}        # -z方向
                    ]
                }
                
                # 获取当前杂化类型对应的轨道组
                if self.current_hybrid_type in hybrid_groups:
                    group = hybrid_groups[self.current_hybrid_type]
                    # 基础颜色列表 - 使用更鲜明的颜色
                    base_colors = [
                        (1.0, 0.2, 0.2),  # 红色
                        (0.2, 0.8, 0.2),  # 绿色
                        (0.2, 0.4, 1.0),  # 蓝色
                        (1.0, 0.8, 0.2),  # 黄色
                        (0.8, 0.2, 1.0),  # 紫色
                        (0.2, 0.8, 0.8)   # 青色
                    ]
                    
                    # 获取当前杂化类型的复选框
                    checkboxes = self.hybrid_checkboxes.get(self.current_hybrid_type, [])
                    
                    for i, coeffs in enumerate(group):
                        # 如果复选框存在且未被选中，则跳过该轨道
                        if i < len(checkboxes) and not checkboxes[i].isChecked():
                            continue
                            
                        # 为当前轨道准备系数
                        orbital_coeffs = [0.0] * 6
                        orbital_types = ['None'] * 6
                        
                        for j, (orb, coeff) in enumerate(coeffs.items()):
                            if j < 6:
                                orbital_types[j] = orb
                                orbital_coeffs[j] = coeff
                        
                        # 从缓存数据计算杂化轨道
                        hybrid = self.data_loader.hybrid_orbital_value(
                            orbital_types, orbital_coeffs, self.display_mode
                        )
                        
                        # 准备点云数据
                        points = []
                        colors_list = []
                        
                        # 获取基础颜色
                        if i < len(base_colors):
                            base_r, base_g, base_b = base_colors[i]
                        else:
                            base_r, base_g, base_b = 1.0, 1.0, 1.0
                        
                        # 遍历所有网格点
                        for x in range(grid_density):
                            for y in range(grid_density):
                                for z in range(grid_density):
                                    # 获取当前点的值
                                    value = hybrid[x, y, z]
                                    abs_value = abs(value)
                                    
                                    # 忽略小于阈值的值
                                    if abs_value < threshold:
                                        continue
                                    
                                    # 计算点位置
                                    pos_x = self.data_loader.X[x, y, z]
                                    pos_y = self.data_loader.Y[x, y, z]
                                    pos_z = self.data_loader.Z[x, y, z]
                                    
                                    # 添加点
                                    points.append([pos_x, pos_y, pos_z])
                                    
                                    # 根据颜色模式设置颜色
                                    if self.color_mode == 0:
                                        # 红蓝配色
                                        r, g, b = self.value_to_color(value)
                                    else:
                                        if value >= 0:
                                        # 正值使用较浅的颜色
                                            r, g, b = base_r, base_g, base_b
                                        else:
                                            # 负值使用较深的颜色
                                            r = base_r * 0.6
                                            g = base_g * 0.6
                                            b = base_b * 0.6
                                    # 根据值的大小调整不透明度
                                    alpha_factor = min(1.0, 0.1 + 0.9 * (abs_value / 0.5)**0.5)
                                    final_alpha = alpha * alpha_factor
                                    colors_list.append([r, g, b, final_alpha])
                        
                        # 转换为numpy数组
                        points = np.array(points, dtype=np.float32)
                        colors_list = np.array(colors_list, dtype=np.float32)
                        
                        # 创建点云对象
                        if len(points) > 0:
                            scatter = gl.GLScatterPlotItem(
                                pos=points,
                                color=colors_list,
                                size=point_size,
                                pxMode=False,
                                glOptions='additive'
                            )
                            self.view.addItem(scatter)
        
        # 自由模式：显示单个杂化轨道
        else:
            # 计算杂化轨道
            hybrid = self.data_loader.hybrid_orbital_value(
                self.selected_orbitals, 
                self.coefficients,
                self.display_mode
            )
            
            # 如果轨道值全为零，则不绘制
            if np.max(np.abs(hybrid)) < 1e-6:
                return
            
            # 准备点云数据
            points = []
            colors = []
            
            # 遍历所有网格点
            for i in range(grid_density):
                for j in range(grid_density):
                    for k in range(grid_density):
                        # 获取当前点的值
                        value = hybrid[i, j, k]
                        abs_value = abs(value)
                        
                        # 忽略小于阈值的值
                        if abs_value < threshold:
                            continue
                        
                        # 计算点位置
                        x = self.data_loader.X[i, j, k]
                        y = self.data_loader.Y[i, j, k]
                        z = self.data_loader.Z[i, j, k]
                        
                        # 添加点
                        points.append([x, y, z])
                        
                        # 根据颜色模式设置颜色
                        if self.color_mode == 0:
                            # 红蓝配色
                            r, g, b = self.value_to_color(value)
                        else:
                            # 多颜色模式（使用固定红色）
                            r, g, b = 1.0, 0.0, 0.0
                        
                        # 根据值的大小调整不透明度
                        alpha_factor = min(1.0, 0.1 + 0.9 * (abs_value / 0.5)**0.5)
                        final_alpha = alpha * alpha_factor
                        colors.append([r, g, b, final_alpha])
            
            # 转换为numpy数组
            points = np.array(points, dtype=np.float32)
            colors = np.array(colors, dtype=np.float32)
            
            # 创建点云对象
            if len(points) > 0:
                scatter = gl.GLScatterPlotItem(
                    pos=points,
                    color=colors,
                    size=point_size,
                    pxMode=False,
                    glOptions='additive'
                )
                self.view.addItem(scatter)
        
        # 添加坐标轴
        axis = gl.GLAxisItem()
        axis.setSize(x=6, y=6, z=6)
        self.view.addItem(axis)
        
        # 添加网格
        grid = gl.GLGridItem()
        grid.setSize(x=20, y=20, z=1)
        grid.setSpacing(2, 2, 2)
        self.view.addItem(grid)
    
    def value_to_color(self, value):
        """将波函数值映射到颜色（蓝-白-红色阶）"""
        # 归一化值到[-1, 1]范围
        normalized_value = np.tanh(value * 3)  # 使用双曲正切增强对比度
        
        if normalized_value < 0:
            # 蓝色渐变（负值）
            intensity = min(1.0, abs(normalized_value))
            r = 0.0
            g = 0.0
            b = 0.5 + 0.5 * intensity
        else:
            # 红色渐变（正值）
            intensity = min(1.0, normalized_value)
            r = 0.5 + 0.5 * intensity
            g = 0.0
            b = 0.0
        
        # 缩小白色区域范围
        if abs(normalized_value) < 0.05:  # 只对非常接近零的值使用白色
            mix_factor = abs(normalized_value) * 20  # 0-1
            r = mix_factor * r + (1 - mix_factor) * 1.0
            g = mix_factor * g + (1 - mix_factor) * 1.0
            b = mix_factor * b + (1 - mix_factor) * 1.0
        
        return r, g, b


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = OrbitalVisualizer()
    window.show()
    sys.exit(app.exec_())