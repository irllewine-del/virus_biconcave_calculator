import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import warnings

warnings.filterwarnings('ignore')

# Электростатический потенциал вирусов на двояковогнутом диске —
# реальной форме эритроцита (параметризация Эванса-Фанга).
#
# Толщина клетки как функция радиуса ρ (0 ≤ ρ ≤ R0):
#   z(ρ) = ± 0.5·R0·√(1 − (ρ/R0)²)·(c0 + c1·(ρ/R0)² + c2·(ρ/R0)⁴)
# даёт характерную вмятину в центре и утолщённый ободок.


# коэффициенты Эванса-Фанга (безразмерные)
C0, C1, C2 = 0.2072, 2.0026, -1.1228


def biconcave_halfthickness(rho, R0):
    """Половина толщины диска f(ρ) = z(ρ) на радиусе ρ."""
    s = np.clip(rho / R0, 0.0, 1.0)
    return 0.5 * R0 * np.sqrt(1 - s**2) * (C0 + C1 * s**2 + C2 * s**4)


class VirusBiconcaveSystem:
    def __init__(self,
                 N_viruses=1545,
                 R0=3.91e-6,          # радиус клетки (диаметр 7.82 мкм)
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
        self.R0 = R0
        self.r_v = r_v
        self.q_v = q_v * self.e
        self.q_ec = q_ec * self.e
        self.eps_r = eps_r
        self.pH = pH
        self.ionic_strength = ionic_strength

        self.k_eff = self.k_0 / eps_r

        self._calculate_debye_length()
        self._calculate_geometry()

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

    def _calculate_geometry(self):
        """Численный расчёт объёма, площади поверхности и эффективного радиуса."""
        rho = np.linspace(0, self.R0, 2000)
        f = biconcave_halfthickness(rho, self.R0)
        fp = np.gradient(f, rho)

        # объём: интеграл 2π·ρ·(2f) dρ
        volume = np.trapz(2 * np.pi * rho * (2 * f), rho)
        # площадь: два листа, элемент 2π·ρ·√(1+f'²) dρ
        area = 2 * np.trapz(2 * np.pi * rho * np.sqrt(1 + fp**2), rho)

        self.volume = volume
        self.surface_area = area
        # эффективный радиус — радиус сферы того же объёма
        self.R_eff = (3 * volume / (4 * np.pi)) ** (1/3)
        # максимальная толщина (у ободка) и толщина в центре
        self.thickness_max = 2 * np.max(f)
        self.thickness_center = 2 * f[0]

        print(f"Объём клетки: {volume*1e18:.2f} мкм^3")
        print(f"Площадь поверхности: {area*1e12:.2f} мкм^2")
        print(f"Толщина: центр {self.thickness_center*1e6:.2f} мкм, "
              f"ободок {self.thickness_max*1e6:.2f} мкм")

    def generate_virus_positions_uniform(self, seed=42):
        """
        Равномерное по площади распределение точек на поверхности диска.
        ρ берётся по обратной функции распределения с весом ρ·√(1+f'²),
        азимут φ — равномерно, знак (верх/низ листа) — случайно.
        """
        np.random.seed(seed)

        # численная функция распределения по ρ
        rho_grid = np.linspace(0, self.R0, 4000)
        f = biconcave_halfthickness(rho_grid, self.R0)
        fp = np.gradient(f, rho_grid)
        weight = rho_grid * np.sqrt(1 + fp**2)        # плотность площади
        cdf = np.cumsum(weight)
        cdf /= cdf[-1]

        u = np.random.random(self.N_viruses)
        rho = np.interp(u, cdf, rho_grid)
        phi = 2 * np.pi * np.random.random(self.N_viruses)
        sign = np.where(np.random.random(self.N_viruses) < 0.5, 1.0, -1.0)

        z = sign * biconcave_halfthickness(rho, self.R0)
        self.positions = np.column_stack([
            rho * np.cos(phi),
            rho * np.sin(phi),
            z,
        ])

        self._calculate_distances()
        print(f"Позиции {self.N_viruses} вирусов сгенерированы "
              f"(равномерно по диску)")

    def _calculate_distances(self):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        self.distances = squareform(pdist(self.positions))
        np.fill_diagonal(self.distances, self.r_v)

    def calculate_potentials_model_B(self, use_debye=True):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        q_ec_changed = self.q_ec + self.N_viruses * self.q_v
        phi_background = self.k_eff * q_ec_changed / self.R_eff

        if use_debye:
            contrib = (self.k_eff * self.q_v / self.distances) * \
                      np.exp(-self.distances / self.lambda_D)
        else:
            contrib = self.k_eff * self.q_v / self.distances

        self.potentials = contrib.sum(axis=1) + phi_background
        self.E_fields = self.potentials / self.r_v
        return self.potentials, self.E_fields

    def calculate_potentials_model_C(self, n_iterations=10, tolerance=1e-6):
        if self.positions is None:
            raise ValueError("Позиции не сгенерированы")

        phi_prev, _ = self.calculate_potentials_model_B(use_debye=True)
        q_ec_changed = self.q_ec + self.N_viruses * self.q_v
        phi_sc = self.k_eff * q_ec_changed / self.R_eff

        contrib = (self.k_eff * self.q_v / self.distances) * \
                  np.exp(-self.distances / self.lambda_D)
        base = contrib.sum(axis=1)

        for iteration in range(n_iterations):
            phi_new = base + phi_sc
            error = np.max(np.abs(phi_new - phi_prev))
            if error < tolerance:
                print(f"СКП сошёлся за {iteration + 1} итераций "
                      f"(ошибка: {error:.2e})")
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
            r_vec = self.positions - self.positions[i]
            r = np.linalg.norm(r_vec, axis=1)
            r[i] = np.inf  # исключаем самодействие
            mag = (self.k_eff * self.q_v**2 / r**2) * np.exp(-r / self.lambda_D)
            forces[i] = np.sum((mag / r)[:, None] * r_vec, axis=0)
        return forces

    def print_statistics(self):
        if self.potentials is None:
            print("Сначала выполните расчёт потенциалов")
            return

        print("\n" + "="*70)
        print("СТАТИСТИКА (ДВОЯКОВОГНУТЫЙ ДИСК)")
        print("="*70)
        print(f"Количество вирусов:          {self.N_viruses}")
        print(f"Радиус клетки R0:            {self.R0*1e6:.2f} мкм")
        print(f"Толщина в центре:            {self.thickness_center*1e6:.2f} мкм")
        print(f"Толщина у ободка:            {self.thickness_max*1e6:.2f} мкм")
        print(f"Объём клетки:                {self.volume*1e18:.2f} мкм^3")
        print(f"Эффективный радиус:          {self.R_eff*1e6:.2f} мкм")
        print(f"Площадь поверхности:         {self.surface_area*1e12:.2f} мкм^2")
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
    def plot_3d_distribution(system, figsize=(11, 8)):
        from mpl_toolkits.mplot3d import Axes3D

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        sizes = (system.potentials - np.min(system.potentials))
        m = np.max(sizes)
        sizes = (40 * sizes / m + 8) if m > 0 else np.full(system.N_viruses, 20)

        scatter = ax.scatter(
            system.positions[:, 0]/1e-6,
            system.positions[:, 1]/1e-6,
            system.positions[:, 2]/1e-6,
            c=system.potentials, s=sizes, cmap='RdYlBu_r',
            alpha=0.7, edgecolors='none'
        )

        # поверхность двояковогнутого диска
        rr = np.linspace(0, system.R0, 60)
        pp = np.linspace(0, 2*np.pi, 60)
        RR, PP = np.meshgrid(rr, pp)
        ZZ = biconcave_halfthickness(RR, system.R0)
        XX = RR * np.cos(PP)
        YY = RR * np.sin(PP)
        for s in (1, -1):
            ax.plot_surface(XX/1e-6, YY/1e-6, s*ZZ/1e-6,
                            alpha=0.10, color='cyan', linewidth=0)

        max_r = system.R0 / 1e-6
        ax.set_xlim(-max_r, max_r)
        ax.set_ylim(-max_r, max_r)
        ax.set_zlim(-max_r, max_r)
        ax.set_box_aspect([1, 1, 1])

        ax.set_xlabel('X (мкм)', fontsize=11)
        ax.set_ylabel('Y (мкм)', fontsize=11)
        ax.set_zlabel('Z (мкм)', fontsize=11)
        ax.set_title('Вирусы на двояковогнутом диске (реальный эритроцит)',
                     fontsize=12, fontweight='bold')

        cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.7)
        cbar.set_label('Потенциал (В)', fontsize=10)
        return fig

    @staticmethod
    def plot_profile(system, figsize=(8, 4)):
        """Профиль сечения диска — наглядная двояковогнутая форма."""
        rho = np.linspace(-system.R0, system.R0, 400)
        f = biconcave_halfthickness(np.abs(rho), system.R0)

        fig, ax = plt.subplots(figsize=figsize)
        ax.fill_between(rho*1e6, -f*1e6, f*1e6, color='salmon', alpha=0.5)
        ax.plot(rho*1e6,  f*1e6, color='darkred', linewidth=1.5)
        ax.plot(rho*1e6, -f*1e6, color='darkred', linewidth=1.5)
        ax.set_xlabel('Радиус ρ (мкм)', fontsize=11)
        ax.set_ylabel('Толщина z (мкм)', fontsize=11)
        ax.set_title('Профиль сечения эритроцита', fontsize=12, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        return fig


def main():
    print("\n" + "="*70)
    print("МОДЕЛИРОВАНИЕ НА ДВОЯКОВОГНУТОМ ДИСКЕ (РЕАЛЬНЫЙ ЭРИТРОЦИТ)")
    print("="*70)

    system = VirusBiconcaveSystem(
        N_viruses=1545,
        R0=3.91e-6,
        r_v=100e-9,
        q_v=40,
        q_ec=-100,
        eps_r=80,
        pH=7.4
    )

    print("\n[1] Генерация позиций вирусов...")
    system.generate_virus_positions_uniform(seed=42)

    print("\n[2] Расчёт потенциалов (модель B)...")
    system.calculate_potentials_model_B(use_debye=True)

    print("\n[3] Статистика")
    system.print_statistics()

    print("\n[4] Расчёт сил взаимодействия...")
    forces = system.calculate_interaction_forces()
    fm = np.linalg.norm(forces, axis=1)
    print(f"Средняя сила: {np.mean(fm):.4e} Н")
    print(f"Макс. сила:   {np.max(fm):.4e} Н")

    print("\n[5] Построение графиков...")
    fig1 = VisualizationTools.plot_3d_distribution(system)
    fig1.savefig('biconcave_3d_distribution.png', dpi=300, bbox_inches='tight')
    print("  Сохранён: biconcave_3d_distribution.png")

    fig2 = VisualizationTools.plot_profile(system)
    fig2.savefig('biconcave_profile.png', dpi=300, bbox_inches='tight')
    print("  Сохранён: biconcave_profile.png")

    print("\n" + "="*70)
    print("ГОТОВО")
    print("="*70)
    return system


if __name__ == '__main__':
    system = main()
    plt.show()
