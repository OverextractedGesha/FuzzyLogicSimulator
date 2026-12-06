from __future__ import annotations

from dataclasses import dataclass

TEMP_UNIVERSE: tuple[float, float] = (0.0, 50.0)
HUMIDITY_UNIVERSE: tuple[float, float] = (0.0, 100.0)
FAN_SPEED_UNIVERSE: tuple[float, float] = (0.0, 3.0)

TEMP_TERMS: tuple[str, ...] = ("T_Low", "T_Medium", "T_High")
HUMIDITY_TERMS: tuple[str, ...] = ("H_Low", "H_Medium", "H_High")
FAN_SPEED_TERMS: tuple[str, ...] = ("FS_Slow", "FS_Medium", "FS_Fast")

# Fuzzy rule table (Fig. 3): (Rule, Temp, Humidity, Fan Speed)
RULE_BASE: tuple[tuple[str, str, str, str], ...] = (
    ("R1", "T_Low", "H_Low", "FS_Slow"),
    ("R2", "T_Low", "H_Medium", "FS_Slow"),
    ("R3", "T_Low", "H_High", "FS_Medium"),
    ("R4", "T_Medium", "H_Low", "FS_Slow"),
    ("R5", "T_Medium", "H_Medium", "FS_Medium"),
    ("R6", "T_Medium", "H_High", "FS_Fast"),
    ("R7", "T_High", "H_Low", "FS_Medium"),
    ("R8", "T_High", "H_Medium", "FS_Fast"),
    ("R9", "T_High", "H_High", "FS_Fast"),
)


# Triangular membership: rising slope (x-a)/(b-a), falling slope (c-x)/(c-b)
def trimf(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


# Trapezoidal membership: 1 on [b, c], rising (x-a)/(b-a), falling (d-x)/(d-c)
def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    if c < x < d:
        return (d - x) / (d - c)
    return 0.0


def linspace(start: float, stop: float, num: int) -> list[float]:
    if num < 2:
        return [float(start)]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


# Numerical integral via trapezoidal rule: sum(0.5 * (y_i + y_{i+1}) * dx)
def trapezoid_integral(y: list[float], x: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    total = 0.0
    for i in range(len(x) - 1):
        dx = x[i + 1] - x[i]
        total += 0.5 * (y[i] + y[i + 1]) * dx
    return total


# IMF Temperature (Fig. 1)
def eval_temp_mf(temp: float) -> dict[str, float]:
    return {
        "T_Low": trapmf(temp, 0.0, 0.0, 10.0, 20.0),      # 1 on [0,10], (20-T)/10 on (10,20)
        "T_Medium": trimf(temp, 15.0, 25.0, 35.0),        # (T-15)/10 on (15,25], (35-T)/10 on (25,35)
        "T_High": trapmf(temp, 30.0, 40.0, 50.0, 50.0),   # (T-30)/10 on (30,40), 1 on [40,50]
    }


# IMF Humidity (Fig. 1)
def eval_humidity_mf(humidity: float) -> dict[str, float]:
    return {
        "H_Low": trapmf(humidity, 0.0, 0.0, 20.0, 40.0),      # 1 on [0,20], (40-H)/20 on (20,40)
        "H_Medium": trimf(humidity, 30.0, 50.0, 70.0),        # (H-30)/20 on (30,50], (70-H)/20 on (50,70)
        "H_High": trapmf(humidity, 60.0, 80.0, 100.0, 100.0), # (H-60)/20 on (60,80), 1 on [80,100]
    }


# OMF Fan Speed (Fig. 2)
def eval_fan_speed_mf(speed: float) -> dict[str, float]:
    return {
        "FS_Slow": trapmf(speed, 0.0, 0.0, 1.0, 1.5),     # 1 on [0,1.0], (1.5-z)/0.5 on (1.0,1.5)
        "FS_Medium": trimf(speed, 1.0, 1.5, 2.0),         # (z-1.0)/0.5 on (1.0,1.5], (2.0-z)/0.5 on (1.5,2.0)
        "FS_Fast": trapmf(speed, 1.5, 2.0, 3.0, 3.0),     # (z-1.5)/0.5 on (1.5,2.0), 1 on [2.0,3.0]
    }


def sample_temp_curves(n_points: int = 501) -> tuple[list[float], dict[str, list[float]]]:
    xs = linspace(TEMP_UNIVERSE[0], TEMP_UNIVERSE[1], n_points)
    curves = {term: [] for term in TEMP_TERMS}
    for x in xs:
        vals = eval_temp_mf(x)
        for term in TEMP_TERMS:
            curves[term].append(vals[term])
    return xs, curves


def sample_humidity_curves(n_points: int = 501) -> tuple[list[float], dict[str, list[float]]]:
    xs = linspace(HUMIDITY_UNIVERSE[0], HUMIDITY_UNIVERSE[1], n_points)
    curves = {term: [] for term in HUMIDITY_TERMS}
    for x in xs:
        vals = eval_humidity_mf(x)
        for term in HUMIDITY_TERMS:
            curves[term].append(vals[term])
    return xs, curves


def sample_fan_speed_curves(n_points: int = 3001) -> tuple[list[float], dict[str, list[float]]]:
    zs = linspace(FAN_SPEED_UNIVERSE[0], FAN_SPEED_UNIVERSE[1], n_points)
    curves = {term: [] for term in FAN_SPEED_TERMS}
    for z in zs:
        vals = eval_fan_speed_mf(z)
        for term in FAN_SPEED_TERMS:
            curves[term].append(vals[term])
    return zs, curves


@dataclass(frozen=True)
class RuleActivation:
    rule_id: str
    temp_term: str
    humidity_term: str
    output_term: str
    temp_degree: float
    humidity_degree: float
    firing_strength: float


@dataclass(frozen=True)
class InferenceResult:
    temp: float
    humidity: float
    temp_mf: dict[str, float]
    humidity_mf: dict[str, float]
    rules: tuple[RuleActivation, ...]
    aggregated_levels: dict[str, float]
    z: list[float]
    omf_curves: dict[str, list[float]]
    clipped_curves: dict[str, list[float]]
    mu_agg: list[float]
    area: float
    first_moment: float
    fan_speed: float

    @property
    def active_rules(self) -> tuple[RuleActivation, ...]:
        return tuple(r for r in self.rules if r.firing_strength > 0.0)

    @property
    def dominant_term(self) -> tuple[str, float]:
        return max(self.aggregated_levels.items(), key=lambda kv: kv[1])


def evaluate_flc(temp: float, humidity: float, n_points: int = 3001) -> InferenceResult:
    t_clamped = max(TEMP_UNIVERSE[0], min(TEMP_UNIVERSE[1], float(temp)))
    h_clamped = max(HUMIDITY_UNIVERSE[0], min(HUMIDITY_UNIVERSE[1], float(humidity)))

    # Step 1: Fuzzification — compute mu(T) and mu(H)
    temp_mf = eval_temp_mf(t_clamped)
    humidity_mf = eval_humidity_mf(h_clamped)

    rules: list[RuleActivation] = []
    aggregated_levels: dict[str, float] = {term: 0.0 for term in FAN_SPEED_TERMS}

    # Step 2: Rule evaluation (Mamdani MIN) — alpha = min(mu_T, mu_H)
    for rule_id, t_term, h_term, out_term in RULE_BASE:
        mu_t = temp_mf[t_term]
        mu_h = humidity_mf[h_term]
        alpha = min(mu_t, mu_h)  # AND operator = min
        rules.append(
            RuleActivation(
                rule_id=rule_id,
                temp_term=t_term,
                humidity_term=h_term,
                output_term=out_term,
                temp_degree=mu_t,
                humidity_degree=mu_h,
                firing_strength=alpha,
            )
        )
        # Step 3: Rule aggregation per output set (Mamdani MAX) — alpha_out = max(alpha_i)
        if alpha > aggregated_levels[out_term]:
            aggregated_levels[out_term] = alpha

    # Step 4: Output clipping (implication = min) and union envelope (aggregation = max)
    z, omf_curves = sample_fan_speed_curves(n_points=n_points)
    clipped_curves: dict[str, list[float]] = {
        term: [min(aggregated_levels[term], mu) for mu in omf_curves[term]]  # clip OMF at alpha_out
        for term in FAN_SPEED_TERMS
    }
    mu_agg: list[float] = [
        max(
            clipped_curves["FS_Slow"][i],
            clipped_curves["FS_Medium"][i],
            clipped_curves["FS_Fast"][i],
        )  # mu_agg(z) = max(mu_Slow_clip(z), mu_Med_clip(z), mu_Fast_clip(z))
        for i in range(len(z))
    ]

    # Step 5: Centroid defuzzification — z* = integral(z * mu_agg(z) dz) / integral(mu_agg(z) dz)
    area = trapezoid_integral(mu_agg, z)                        # denominator: integral(mu_agg(z) dz)
    z_times_mu = [z[i] * mu_agg[i] for i in range(len(z))]      # integrand: z * mu_agg(z)
    first_moment = trapezoid_integral(z_times_mu, z)            # numerator: integral(z * mu_agg(z) dz)
    fan_speed = first_moment / area if area > 0.0 else 0.0      # z* = numerator / denominator

    return InferenceResult(
        temp=t_clamped,
        humidity=h_clamped,
        temp_mf=temp_mf,
        humidity_mf=humidity_mf,
        rules=tuple(rules),
        aggregated_levels=aggregated_levels,
        z=z,
        omf_curves=omf_curves,
        clipped_curves=clipped_curves,
        mu_agg=mu_agg,
        area=area,
        first_moment=first_moment,
        fan_speed=fan_speed,
    )
