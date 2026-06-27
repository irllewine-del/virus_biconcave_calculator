import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import warnings

warnings.filterwarnings('ignore')

# Электростатический потенциал вирусов на эллипсоидальном эритроците
# Эритроцит аппроксимируется сплюснутым эллипсоидом (a=b > c)
# Равномерное распределение точек по поверхности с учётом якобиана


class EllipsoidEritrocyteSystem:
    def __init__(self,
                 N_viruses=1545,
                 a=4e-6,             # полуось X = Y (экваториальный радиус), м
                 c=1e-6,             # полуось Z (полярный радиус, толщина), м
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
        self.a = a      # полуось X
        self.b = a      # полуось Y (совпадает с a — тело вращения)
        self.c = c      # полуось Z
        self.r_v = r_v
        self.q_v = q_v * self.e
        self.q_ec = q_ec * self.e
        self.eps_r = eps_r
        self.pH = pH
        self.ionic_strength = ionic_strength

        self.k_eff = self.k_0 / eps_r

        # Эффективный радиус эллипсоида — среднегеометрический
        # используется для фонового потенциала эритроцита
        self.R_eff = (self.a**2 * self.c) ** (1/3)

        self._calculate_debye_length()
        self._calculate_surface_area()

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

    def _calculate_surface_area(self):
        # Площадь поверхности сплюснутого эллипсоида (a=b > c)
        # S = 2π·a² · (1 + (c²/(a²·e))·arctanh(e))  где e = sqrt(1 - c²/a²)
        e = np.sqrt(1 - (self.c/self.a)**2)
        if e < 1e-10:
            self.surface_area = 4 * np.pi * self.a**2
        else:
            self.surface_area = 2 * np.pi * self.a**2 * (
                1 + (self.c**2 / (self.a**2 * e)) * np.arctanh(e)
            )
        print(f"Площадь поверхности: {self.surface_area*1e12:.2f} мкм²")

    def generate_virus_positions_uniform(self, seed=42):
        """
        Равномерное распределение по поверхности эллипсоида методом отбора.
        Генерируем точки на сфере, проектируем на эллипсоид,
        затем делаем rejection sampling с якобианом поверхности.
        """
        np.random.seed(seed)

        positions = []
        attempts = 0
        max_attempts = self.N_viruses * 100

        # Максимальный якобиан (для нормировки при rejection sampling)
        # J(theta) = sqrt((a²cos²θ + c²sin²θ)·sin²θ) · a
        # максимум ищем численно
        theta_test = np.linspace(0, np.pi, 1000)
        J_test = np.sqrt(
            (self.a**2 * np.cos(theta_test)**2 + self.c**2 * np.sin(theta_test)**2)
        ) * self.a * np.sin(theta_test)
        J_max = np.max(J_test)

        while len(positions) < self.N_viruses and attempts < max_attempts:
            # Случайные углы
            theta = np.arccos(2 * np.random.random() - 1)
            phi = 2 * np.pi * np.random.random()

            # Якобиан в данной точке
            J = np.sqrt(
                self.a**2 * np.cos(theta)**2 + self.c**2 * np.sin(theta)**2
            ) * self.a * np.sin(theta)

            # Отбор пропорционально якобиану
            if np.random.random() < J / J_max:
                x = self.a * np.sin(theta) * np.cos(phi)
                y = self.a * np.sin(theta) * np.sin(phi)
                z = self.c * np.cos(theta)
                positions.append([x, y, z])

            attempts += 1

        if len(positions) < self.N_viruses:
            raise RuntimeError(
                f"Не удалось сгенерировать достаточно точек за {max_attempts} попыток. "
                f"Сгенерировано: {len(positions)}"
            )

        self.positions = np.array(positions[:self.N_viruses])
        self._calculate_distances()
        print(f"Позиции {self.N_viruses} вирусов сгенерированы (равномерно по эллипсоиду)")

    def generate_virus_positions_fibonacci(self, seed=42):
        """
        Быстрая генерация через спираль Фибоначчи на сфере с проекцией на эллипсоид.
        Распределение НЕ равномерно по площади, но быстро и воспроизводимо.
        """
        np.random.seed(seed)
        indices = np.arange(0, self.N_viruses, dtype=float) + 0.5
        theta = np.arccos(1 - 2*indices/self.N_viruses)
        phi = np.pi * (1 + 5**0.5) * indices

        self.positions = np.array([
            [self.a * np.sin(theta[i]) * np.cos(phi[i]),
             self.a * np.sin(theta[i]) * np.sin(phi[i]),
             self.c * np.cos(theta[i])]
            for i in range(self.N_viruses)
        ])

        self._calculate_distances()
        print(f"Позиции {self.N_viruses} вирусов сгенерированы (Фибоначчи, проекция на эллипсоид)")

    def _calculate_distances(self):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        self.distances = squareform(pdist(self.positions))
        np.fill_diagonal(self.distances, self.r_v)

    def _local_curvature_radius(self, pos):
        """
        Средний радиус кривизны эллипсоида в точке (x, y, z).
        Используется для локального нормального вектора и собственного потенциала.
        R_curv = (a²c²) / (a²sin²θ·c² + c²cos²θ·a²)^(3/2) * a  (упрощённо)
        Для сплюснутого эллипсоида: R_eq = a²/c, R_pol = c²/a
        """
        r_xy = np.sqrt(pos[0]**2 + pos[1]**2)
        # Параметрический угол theta
        theta = np.arctan2(r_xy / self.a, pos[2] / self.c)
        # Главные радиусы кривизны
        denom = (self.a**2 * np.sin(theta)**2 + self.c**2 * np.cos(theta)**2)
        R1 = self.a**2 * self.c**2 / denom**(3/2)   # меридиональный
        R2 = self.a**2 / np.sqrt(denom)               # нормальный
        return (R1 + R2) / 2

    def calculate_potentials_model_A(self):
        q_ec_changed = self.q_ec + self.N_viruses * self.q_v
        phi_background = self.k_eff * q_ec_changed / self.R_eff
        phi_self = self.k_eff * self.q_v / self.r_v

        # Среднее расстояние между вирусами на эллипсоиде
        avg_distance = 0.75 * self.R_eff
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
        phi_background = self.k_eff * q_ec_changed / self.R_eff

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
            phi_sc = self.k_eff * q_ec_changed / self.R_eff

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
        print("СТАТИСТИКА (ЭЛЛИПСОИДАЛЬНЫЙ ЭРИТРОЦИТ)")
        print("="*70)
        print(f"Количество вирусов:          {self.N_viruses}")
        print(f"Полуось a=b (экватор):       {self.a*1e6:.1f} мкм")
        print(f"Полуось c (полюс):           {self.c*1e6:.1f} мкм")
        print(f"Эффективный радиус:          {self.R_eff*1e6:.2f} мкм")
        print(f"Площадь поверхности:         {self.surface_area*1e12:.2f} мкм²")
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
    def plot_virus_3d_distribution(system, figsize=(12, 8)):
        from mpl_toolkits.mplot3d import Axes3D

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        sizes = (system.potentials - np.min(system.potentials))
        if np.max(sizes) > 0:
            sizes = 50 * sizes / np.max(sizes) + 10
        else:
            sizes = np.full(system.N_viruses, 20)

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

        # Поверхность эллипсоида
        u = np.linspace(0, 2 * np.pi, 40)
        v = np.linspace(0, np.pi, 25)
        x_ell = (system.a/1e-6) * np.outer(np.cos(u), np.sin(v))
        y_ell = (system.a/1e-6) * np.outer(np.sin(u), np.sin(v))
        z_ell = (system.c/1e-6) * np.outer(np.ones(np.size(u)), np.cos(v))

        ax.plot_surface(x_ell, y_ell, z_ell, alpha=0.08, color='cyan')

        max_range = system.a / 1e-6
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)
        ax.set_box_aspect([1, 1, 1])

        ax.set_xlabel('X (мкм)', fontsize=11)
        ax.set_ylabel('Y (мкм)', fontsize=11)
        ax.set_zlabel('Z (мкм)', fontsize=11)
        ax.set_title(
            f'3D распределение вирусов на эллипсоидальном эритроците\n'
            f'a=b={system.a*1e6:.1f} мкм, c={system.c*1e6:.1f} мкм',
            fontsize=11, fontweight='bold'
        )

        cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Потенциал (В)', fontsize=10)

        return fig

    @staticmethod
    def plot_polar_vs_equatorial(system, figsize=(12, 5)):
        """
        Анализ зависимости потенциала от широты на эллипсоиде.
        Показывает, отличаются ли потенциалы у полюсов и экватора.
        """
        if system.positions is None or system.potentials is None:
            raise ValueError("Нет данных для построения")

        # Угол от экватора (широта)
        r_xy = np.sqrt(system.positions[:, 0]**2 + system.positions[:, 1]**2)
        latitude = np.degrees(np.arctan2(system.positions[:, 2], r_xy))

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        ax = axes[0]
        scatter = ax.scatter(latitude, system.potentials, c=system.potentials,
                             cmap='RdYlBu_r', s=15, alpha=0.5)
        ax.set_xlabel('Широта (°)', fontsize=11)
        ax.set_ylabel('Потенциал (В)', fontsize=11)
        ax.set_title('Потенциал vs широта на эллипсоиде', fontsize=12, fontweight='bold')
        ax.axvline(0, color='grey', linestyle='--', linewidth=0.8, label='Экватор')
        ax.axvline(90, color='orange', linestyle='--', linewidth=0.8, label='Полюс')
        ax.axvline(-90, color='orange', linestyle='--', linewidth=0.8)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        plt.colorbar(scatter, ax=ax).set_label('Потенциал (В)', fontsize=9)

        # Бинированное среднее
        ax = axes[1]
        bins = np.linspace(-90, 90, 19)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_means = []
        bin_stds = []
        for i in range(len(bins)-1):
            mask = (latitude >= bins[i]) & (latitude < bins[i+1])
            if mask.sum() > 0:
                bin_means.append(np.mean(system.potentials[mask]))
                bin_stds.append(np.std(system.potentials[mask]))
            else:
                bin_means.append(np.nan)
                bin_stds.append(np.nan)

        bin_means = np.array(bin_means)
        bin_stds = np.array(bin_stds)
        valid = ~np.isnan(bin_means)

        ax.plot(bin_centers[valid], bin_means[valid], 'b-o', markersize=5, label='Среднее')
        ax.fill_between(bin_centers[valid],
                        bin_means[valid] - bin_stds[valid],
                        bin_means[valid] + bin_stds[valid],
                        alpha=0.3, color='blue', label='±σ')
        ax.set_xlabel('Широта (°)', fontsize=11)
        ax.set_ylabel('Потенциал (В)', fontsize=11)
        ax.set_title('Средний потенциал по широте', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        return fig


def main():
    print("\n" + "="*70)
    print("МОДЕЛИРОВАНИЕ НА ЭЛЛИПСОИДАЛЬНОМ ЭРИТРОЦИТЕ")
    print("="*70)

    system = EllipsoidEritrocyteSystem(
        N_viruses=1545,
        a=4e-6,      # экваториальный радиус, 4 мкм
        c=1e-6,      # полярный радиус, 1 мкм (сплюснутый)
        r_v=100e-9,
        q_v=40,
        q_ec=-100,
        eps_r=80,
        pH=7.4
    )

    print(f"\nФорм-фактор (a/c): {system.a/system.c:.1f}")

    print("\n[1] Генерация позиций вирусов...")
    system.generate_virus_positions_fibonacci(seed=42)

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
    fig1.savefig('ellipsoid_potential_distribution.png', dpi=300, bbox_inches='tight')
    print("  Сохранён: ellipsoid_potential_distribution.png")

    fig2 = VisualizationTools.plot_virus_3d_distribution(system)
    fig2.savefig('ellipsoid_3d_distribution.png', dpi=300, bbox_inches='tight')
    print("  Сохранён: ellipsoid_3d_distribution.png")

    fig3 = VisualizationTools.plot_polar_vs_equatorial(system)
    fig3.savefig('ellipsoid_latitude_analysis.png', dpi=300, bbox_inches='tight')
    print("  Сохранён: ellipsoid_latitude_analysis.png")

    print("\n" + "="*70)
    print("ГОТОВО")
    print("="*70)

    return system


if __name__ == '__main__':
    system = main()
    plt.show()
