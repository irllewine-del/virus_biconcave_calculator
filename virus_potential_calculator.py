import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import warnings

warnings.filterwarnings('ignore')

# Электростатический потенциал вирусов на эритроцитах
# на основе модели Дебая-Хюккеля в биологических системах


class VirusEritrocyteSystem:
    def __init__(self,
                 N_viruses=1545,
                 R_ec=4e-6,
                 r_v=100e-9,
                 q_v=40,
                 q_ec=-100,
                 eps_r=80,
                 pH=7.4,
                 ionic_strength=0.15):

        self.e = 1.602176634e-19
        self.k_0 = 8.9875517923e9
        self.k_B = 1.380649e-23
        self.T = 310
        self.eps_0 = 8.8541878128e-12

        self.N_viruses = N_viruses
        self.R_ec = R_ec
        self.r_v = r_v
        self.q_v = q_v * self.e
        self.q_ec = q_ec * self.e
        self.eps_r = eps_r
        self.pH = pH
        self.ionic_strength = ionic_strength

        self.k_eff = self.k_0 / eps_r
        self._calculate_debye_length()

        self.positions = None
        self.distances = None
        self.potentials = None
        self.E_fields = None
        
    def _calculate_debye_length(self):
        N_A = 6.02214076e23
        denominator = 2 * self.e**2 * N_A * self.ionic_strength
        self.lambda_D = np.sqrt(
            (self.eps_0 * self.eps_r * self.k_B * self.T) / denominator
        )
        print(f"Длина Дебая: {self.lambda_D*1e9:.2f} нм")
        
    def generate_virus_positions_uniform(self, seed=42):
        np.random.seed(seed)
        indices = np.arange(0, self.N_viruses, dtype=float) + 0.5
        theta = np.arccos(1 - 2*indices/self.N_viruses)
        phi = np.pi * (1 + 5**0.5) * indices

        self.positions = np.array([
            [self.R_ec * np.sin(theta[i]) * np.cos(phi[i]),
             self.R_ec * np.sin(theta[i]) * np.sin(phi[i]),
             self.R_ec * np.cos(theta[i])]
            for i in range(self.N_viruses)
        ])

        self._calculate_distances()
        print(f"Позиции {self.N_viruses} вирусов сгенерированы (Фибоначчи)")
        
    def generate_virus_positions_random(self, seed=42):
        np.random.seed(seed)
        theta = np.arccos(2 * np.random.random(self.N_viruses) - 1)
        phi = 2 * np.pi * np.random.random(self.N_viruses)

        self.positions = np.array([
            [self.R_ec * np.sin(theta[i]) * np.cos(phi[i]),
             self.R_ec * np.sin(theta[i]) * np.sin(phi[i]),
             self.R_ec * np.cos(theta[i])]
            for i in range(self.N_viruses)
        ])

        self._calculate_distances()
        print(f"Позиции {self.N_viruses} вирусов сгенерированы (случайно)")
        
    def _calculate_distances(self):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        self.distances = squareform(pdist(self.positions))
        np.fill_diagonal(self.distances, self.r_v)

    def potential_debye_huckel(self, r):
        if r < self.lambda_D:
            return self.k_eff / r
        return (self.k_eff / r) * np.exp(-r / self.lambda_D)
    
    def calculate_potentials_model_A(self):
        q_ec_changed = self.q_ec + self.N_viruses * self.q_v
        phi_background = self.k_eff * q_ec_changed / self.R_ec
        phi_self = self.k_eff * self.q_v / self.r_v

        avg_distance = (3/4) * self.R_ec
        phi_avg_inter = self.k_eff * self.q_v * (self.N_viruses - 1) / avg_distance

        phi_total = phi_self + phi_background + phi_avg_inter
        self.potentials = np.ones(self.N_viruses) * phi_total
        self.E_fields = self.potentials / self.r_v

        return self.potentials, self.E_fields
    
    def calculate_potentials_model_B(self, use_debye=True):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        self.potentials = np.zeros(self.N_viruses)
        q_ec_changed = self.q_ec + self.N_viruses * self.q_v
        phi_background = self.k_eff * q_ec_changed / self.R_ec

        for i in range(self.N_viruses):
            phi_i = 0
            for j in range(self.N_viruses):
                r_ij = self.distances[i, j]
                if use_debye:
                    if r_ij < self.lambda_D:
                        phi_i += self.k_eff * self.q_v / r_ij
                    else:
                        phi_i += (self.k_eff * self.q_v / r_ij) * np.exp(-r_ij / self.lambda_D)
                else:
                    phi_i += self.k_eff * self.q_v / r_ij

            self.potentials[i] = phi_i + phi_background

        self.E_fields = self.potentials / self.r_v
        return self.potentials, self.E_fields
    
    def calculate_potentials_model_C(self, n_iterations=10, tolerance=1e-6):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        phi_prev, _ = self.calculate_potentials_model_B(use_debye=True)

        for iteration in range(n_iterations):
            phi_new = np.zeros(self.N_viruses)
            q_ec_changed = self.q_ec + self.N_viruses * self.q_v
            phi_sc = self.k_eff * q_ec_changed / self.R_ec

            for i in range(self.N_viruses):
                phi_i = 0
                for j in range(self.N_viruses):
                    r_ij = self.distances[i, j]
                    if r_ij < self.lambda_D:
                        phi_i += self.k_eff * self.q_v / r_ij
                    else:
                        phi_i += (self.k_eff * self.q_v / r_ij) * np.exp(-r_ij / self.lambda_D)
                phi_new[i] = phi_i + phi_sc

            error = np.max(np.abs(phi_new - phi_prev))
            if error < tolerance:
                print(f"СКП сошёлся за {iteration + 1} итераций (ошибка: {error:.2e})")
                break

            phi_prev = phi_new

        self.potentials = phi_new
        self.E_fields = self.potentials / self.r_v
        return self.potentials, self.E_fields
    
    def calculate_interaction_forces(self):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        forces = np.zeros((self.N_viruses, 3))

        for i in range(self.N_viruses):
            for j in range(self.N_viruses):
                if i != j:
                    r_vec = self.positions[j] - self.positions[i]
                    r = np.linalg.norm(r_vec)
                    r_unit = r_vec / r

                    if r > self.lambda_D:
                        magnitude = (self.k_eff * self.q_v**2 / r**2) * np.exp(-r / self.lambda_D)
                    else:
                        magnitude = self.k_eff * self.q_v**2 / r**2

                    forces[i] += magnitude * r_unit

        return forces
    
    def print_statistics(self):
        if self.potentials is None:
            print("Сначала выполните расчёт потенциалов")
            return

        print("\n" + "="*70)
        print("СТАТИСТИКА")
        print("="*70)
        print(f"Количество вирусов:          {self.N_viruses}")
        print(f"Радиус эритроцита:           {self.R_ec*1e6:.1f} мкм")
        print(f"Радиус вируса:               {self.r_v*1e9:.1f} нм")
        print(f"Заряд вируса:                {self.q_v/self.e:.1f} e₀")
        print(f"Диэлектрическая проницаемость: {self.eps_r}")
        print(f"Длина Дебая:                 {self.lambda_D*1e9:.3f} нм")
        print("-"*70)

        print(f"\nПотенциалы:")
        print(f"  Среднее:    {np.mean(self.potentials):.4e} В")
        print(f"  Разброс:    {np.std(self.potentials):.4e} В")
        print(f"  Минимум:    {np.min(self.potentials):.4e} В")
        print(f"  Максимум:   {np.max(self.potentials):.4e} В")
        print(f"  Медиана:    {np.median(self.potentials):.4e} В")

        print(f"\nНапряжённость поля:")
        print(f"  Среднее:    {np.mean(self.E_fields):.4e} В/м")
        print(f"  Разброс:    {np.std(self.E_fields):.4e} В/м")
        print(f"  Минимум:    {np.min(self.E_fields):.4e} В/м")
        print(f"  Максимум:   {np.max(self.E_fields):.4e} В/м")

        print("\n" + "="*70)


class VisualizationTools:
    @staticmethod
    def plot_potential_distribution(system, figsize=(15, 5)):
        fig, axes = plt.subplots(1, 3, figsize=figsize)

        ax = axes[0]
        ax.hist(system.potentials, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(system.potentials), color='red', linestyle='--',
                   label=f'Среднее: {np.mean(system.potentials):.2e} В')
        ax.set_xlabel('Потенциал (В)', fontsize=11)
        ax.set_ylabel('Количество', fontsize=11)
        ax.set_title('Распределение потенциалов', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)

        ax = axes[1]
        ax.hist(system.E_fields, bins=50, color='coral', edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(system.E_fields), color='darkred', linestyle='--',
                   label=f'Среднее: {np.mean(system.E_fields):.2e} В/м')
        ax.set_xlabel('Напряжённость поля (В/м)', fontsize=11)
        ax.set_ylabel('Количество', fontsize=11)
        ax.set_title('Распределение напряжённости', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)

        ax = axes[2]
        scatter = ax.scatter(range(system.N_viruses), system.potentials/system.potentials.max(),
                            c=system.potentials, cmap='RdYlGn', s=20, alpha=0.6)
        ax.set_xlabel('Номер вируса', fontsize=11)
        ax.set_ylabel('Нормализованный потенциал', fontsize=11)
        ax.set_title('Потенциалы по позициям', fontsize=12, fontweight='bold')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Потенциал (В)', fontsize=10)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_virus_3d_distribution(system, figsize=(10, 8)):
        from mpl_toolkits.mplot3d import Axes3D

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        sizes = (system.potentials - np.min(system.potentials))
        sizes = 50 * sizes / np.max(sizes) + 10

        scatter = ax.scatter(
            system.positions[:, 0]/1e-6,
            system.positions[:, 1]/1e-6,
            system.positions[:, 2]/1e-6,
            c=system.potentials,
            s=sizes,
            cmap='RdYlBu_r',
            alpha=0.6,
            edgecolors='black',
            linewidth=0.3
        )

        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 20)
        x_sphere = (system.R_ec/1e-6) * np.outer(np.cos(u), np.sin(v))
        y_sphere = (system.R_ec/1e-6) * np.outer(np.sin(u), np.sin(v))
        z_sphere = (system.R_ec/1e-6) * np.outer(np.ones(np.size(u)), np.cos(v))

        ax.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.1, color='cyan')

        max_range = system.R_ec / 1e-6
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)
        ax.set_box_aspect([1, 1, 1])

        ax.set_xlabel('X (мкм)', fontsize=11)
        ax.set_ylabel('Y (мкм)', fontsize=11)
        ax.set_zlabel('Z (мкм)', fontsize=11)
        ax.set_title('3D распределение вирусов на эритроците', fontsize=12, fontweight='bold')

        cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Потенциал (В)', fontsize=10)

        return fig
    
    @staticmethod
    def compare_models(system):
        print("\nСравнение моделей...")

        phi_A, E_A = system.calculate_potentials_model_A()
        phi_B, E_B = system.calculate_potentials_model_B(use_debye=True)

        system_small = VirusEritrocyteSystem(
            N_viruses=min(500, system.N_viruses),
            R_ec=system.R_ec,
            r_v=system.r_v,
            q_v=system.q_v/system.e,
            q_ec=system.q_ec/system.e,
            eps_r=system.eps_r
        )
        system_small.positions = system.positions[:500] if system.N_viruses > 500 else system.positions
        system_small._calculate_distances()
        phi_C, E_C = system_small.calculate_potentials_model_C(n_iterations=5)

        fig, axes = plt.subplots(2, 3, figsize=(16, 8))

        models = ['Модель A (глобальная)', 'Модель B (локальная)', 'Модель C (СКП)']
        potentials = [phi_A[:len(phi_C)], phi_B[:len(phi_C)], phi_C]

        for idx, (ax, model, phi) in enumerate(zip(axes[0], models, potentials)):
            ax.hist(phi, bins=40, color=['steelblue', 'coral', 'lightgreen'][idx],
                   edgecolor='black', alpha=0.7)
            ax.set_ylabel('Частота', fontsize=10)
            ax.set_title(f'{model}\n<φ>={np.mean(phi):.2e} В', fontsize=11, fontweight='bold')
            ax.grid(alpha=0.3)

        for idx, (ax, model, phi) in enumerate(zip(axes[1], models, potentials)):
            ax.boxplot([phi], labels=[model])
            ax.set_ylabel('Потенциал (В)', fontsize=10)
            ax.grid(alpha=0.3)

        axes[1, 0].set_ylabel('Потенциал (В)', fontsize=10)

        plt.tight_layout()
        return fig


def main():
    print("\n" + "="*70)
    print("МОДЕЛИРОВАНИЕ ЭЛЕКТРОСТАТИЧЕСКОГО ПОТЕНЦИАЛА")
    print("="*70)

    system = VirusEritrocyteSystem(
        N_viruses=1545,
        R_ec=4e-6,
        r_v=100e-9,
        q_v=40,
        q_ec=-100,
        eps_r=80,
        pH=7.4
    )

    print("\n[1] Генерация позиций вирусов...")
    system.generate_virus_positions_uniform(seed=42)

    print("\n[2] Расчёт потенциалов (модель B)...")
    phi, E = system.calculate_potentials_model_B(use_debye=True)

    print("\n[3] Статистика")
    system.print_statistics()

    print("\n[4] Расчёт сил взаимодействия...")
    forces = system.calculate_interaction_forces()
    force_magnitudes = np.linalg.norm(forces, axis=1)
    print(f"Средняя сила: {np.mean(force_magnitudes):.4e} Н")
    print(f"Макс. сила:   {np.max(force_magnitudes):.4e} Н")

    print("\n[5] Построение графиков...")
    fig1 = VisualizationTools.plot_potential_distribution(system)
    fig1.savefig('potential_distribution.png', dpi=300, bbox_inches='tight')
    print("  Сохранён: potential_distribution.png")

    fig2 = VisualizationTools.plot_virus_3d_distribution(system)
    fig2.savefig('virus_3d_distribution.png', dpi=300, bbox_inches='tight')
    print("  Сохранён: virus_3d_distribution.png")

    print("\n" + "="*70)
    print("ГОТОВО")
    print("="*70)

    return system


if __name__ == '__main__':
    system = main()
    plt.show()
