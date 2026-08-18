import numpy as np
from scipy.special import sph_harm
import os

class OrbitalPrecomputer:
    def __init__(self, grid_density=80, radius=5.0):
        self.grid_density = grid_density
        self.radius = radius
        self.create_grid()
    
    def create_grid(self):
        """创建三维计算网格"""
        print("创建计算网格...")
        x = np.linspace(-self.radius, self.radius, self.grid_density)
        y = np.linspace(-self.radius, self.radius, self.grid_density)
        z = np.linspace(-self.radius, self.radius, self.grid_density)
        self.X, self.Y, self.Z = np.meshgrid(x, y, z, indexing='ij')
        
        # 转换为球坐标
        self.R = np.sqrt(self.X**2 + self.Y**2 + self.Z**2 + 1e-10)
        self.Theta = np.arccos(self.Z / self.R)
        self.Phi = np.arctan2(self.Y, self.X)
    
    def atomic_orbital_complex(self, orbital_type):
        """计算原子轨道波函数"""
        r = self.R
        theta = self.Theta
        phi = self.Phi
        
        # 径向部分 (简化模型)
        radial = np.exp(-r)
        
        if orbital_type == 's':
            # s轨道 (l=0, m=0)
            return radial * sph_harm(0, 0, phi, theta).real
        
        elif orbital_type == 'px':
            # px轨道 (l=1, m=1 和 m=-1 的组合)
            Y1 = sph_harm(1, 1, phi, theta)
            Y2 = sph_harm(-1, 1, phi, theta)
            return radial * np.sqrt(0.5) * (Y1 - Y2).real
        
        elif orbital_type == 'py':
            # py轨道 (l=1, m=1 和 m=-1 的组合)
            Y1 = sph_harm(1, 1, phi, theta)
            Y2 = sph_harm(-1, 1, phi, theta)
            return radial * np.sqrt(0.5) * (Y1 + Y2).imag
        
        elif orbital_type == 'pz':
            # pz轨道 (l=1, m=0)
            return radial * sph_harm(0, 1, phi, theta).real
        
        elif orbital_type == 'dxy':
            # dxy轨道 (l=2, m=2 和 m=-2 的组合)
            Y1 = sph_harm(2, 2, phi, theta)
            Y2 = sph_harm(-2, 2, phi, theta)
            return radial * np.sqrt(0.5) * (Y1 - Y2).imag
        
        elif orbital_type == 'dz2':
            # dz2轨道 (l=2, m=0)
            return radial * sph_harm(0, 2, phi, theta).real
        
        elif orbital_type == 'dxz':
            # dxz轨道 (l=2, m=1 和 m=-1 的组合)
            Y1 = sph_harm(1, 2, phi, theta)
            Y2 = sph_harm(-1, 2, phi, theta)
            return radial * np.sqrt(0.5) * (Y1 - Y2).real
        
        elif orbital_type == 'dyz':
            # dyz轨道 (l=2, m=1 和 m=-1 的组合)
            Y1 = sph_harm(1, 2, phi, theta)
            Y2 = sph_harm(-1, 2, phi, theta)
            return radial * np.sqrt(0.5) * (Y1 + Y2).imag
        
        elif orbital_type == 'dx2y2':
            # dx2-y2轨道 (l=2, m=2 和 m=-2 的组合)
            Y1 = sph_harm(2, 2, phi, theta)
            Y2 = sph_harm(-2, 2, phi, theta)
            return radial * np.sqrt(0.5) * (Y1 + Y2).real
        
        else:
            return np.zeros_like(self.R, dtype=complex)
    
    def compute_all_orbitals(self):
        """计算所有轨道的数据"""
        orbitals = ['s', 'px', 'py', 'pz', 'dxy', 'dz2', 'dxz', 'dyz', 'dx2y2']
        orbital_data = {}
        
        for orbital in orbitals:
            print(f"计算 {orbital} 轨道...")
            # 计算复数波函数
            psi = self.atomic_orbital_complex(orbital)
            
            # 计算概率密度、实部和虚部
            probability_density = np.abs(psi)**2
            
            orbital_data[orbital] = {
                'probability': probability_density,
                'psi': psi
            }
        
        return orbital_data
    
    def save_data(self, orbital_data, filename='orbital_data.npz'):
        """保存轨道数据到文件"""
        print("保存数据到文件...")
        
        # 准备要保存的数据
        save_dict = {
            'grid_density': self.grid_density,
            'radius': self.radius,
            'X': self.X,
            'Y': self.Y,
            'Z': self.Z
        }
        
        # 添加每个轨道的数据
        for orbital, data in orbital_data.items():
            save_dict[f'{orbital}_probability'] = data['probability']
            save_dict[f'{orbital}_psi'] = data['psi']
        
        # 保存到文件
        np.savez_compressed(filename, **save_dict)
        print(f"数据已保存到 {filename}")

def main():
    print("开始预计算轨道数据...")
    
    # 创建预计算器
    precomputer = OrbitalPrecomputer(grid_density=100, radius=4.5)
    
    # 计算所有轨道
    orbital_data = precomputer.compute_all_orbitals()
    
    # 保存数据
    precomputer.save_data(orbital_data, 'orbital_data.npz')
    
    print("预计算完成！")
    
    # 显示文件大小
    file_size = os.path.getsize('orbital_data.npz') / (1024 * 1024)  # MB
    print(f"数据文件大小: {file_size:.2f} MB")

if __name__ == '__main__':
    main()