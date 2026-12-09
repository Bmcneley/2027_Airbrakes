"""
Placeholder airbrake simulation for the CyLaunch subscale.

Uses the same rocket as plot_flight.py (built from parameters.json) and adds a
RocketPy air-brake system with a simple apogee-targeting controller.

    python airbrakes_sim.py                       # target from AIRBRAKE config below
    python airbrakes_sim.py --target 2000         # override target apogee (ft AGL)
    python airbrakes_sim.py --no-show             # just save airbrakes_results.png

Everything marked PLACEHOLDER is a guess -- swap in real numbers once the
hardware (flap size, servo speed, Cd from CFD/wind tunnel/flight data) exists.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rocketpy import Flight

from plot_flight import M_TO_FT, build_rocket, fn_array

# ----------------------------------------------------------------------------
# PLACEHOLDER airbrake + controller settings
# ----------------------------------------------------------------------------
AIRBRAKE = {
    "target_apogee_m": 4500 / M_TO_FT,  # mission target: 4500 ft AGL
    "n_flaps": 4,
    "flap_area_each_m2": 2.59 * 0.0254**2,  # 2.59 in² (16.71 cm²) per flap at full deploy
    # Scale the rocket's Cd curve so the no-brake apogee matches this value (ft AGL).
    # None -> use the OpenRocket apogee stored in parameters.json; False -> no calibration.
    "baseline_apogee_ft": 4813.0,   # OpenRocket "Ideal Conditions", fivefifteen_10_26 6.ork
    "cd_full": 1.2,               # PLACEHOLDER flat-plate-ish Cd, referenced to flap area
    "servo_full_travel_s": 0.4,   # PLACEHOLDER time to go 0 -> 100 %
    "controller_hz": 20,          # how often the flight computer updates
    "deploy_delay_after_burnout_s": 0.5,  # rules usually forbid deploying under thrust
}

G = 9.80665


def flap_area(cfg):
    return cfg["n_flaps"] * cfg["flap_area_each_m2"]


def brake_cd(deployment, mach):
    """Cd of the brakes (referenced to full flap area) vs deployment & Mach.
    PLACEHOLDER: linear in deployment, no Mach effect."""
    return AIRBRAKE["cd_full"] * deployment


# ----------------------------------------------------------------------------
# Apogee predictor + controller
# ----------------------------------------------------------------------------


def make_controller(env, rocket, drag_clean, cfg, log):
    burnout = rocket.motor.burn_out_time
    a_body = np.pi * rocket.radius**2
    a_brake = flap_area(cfg)
    max_rate = 1.0 / cfg["servo_full_travel_s"]

    # Lookup tables so the in-flight predictor is fast (like a flight computer would)
    h_grid = np.linspace(0, 4000, 401)
    rho_tab = np.array([env.density(h + env.elevation) for h in h_grid])
    sos_tab = np.array([env.speed_of_sound(h + env.elevation) for h in h_grid])
    mach_tab, cd_tab = drag_clean[:, 0], drag_clean[:, 1]

    def predict_apogee(t, z, vz, deployment, dt=0.05):
        """Integrate a 1-D vertical coast with altitude-varying density and Cd(Mach),
        holding the brake deployment constant. Returns predicted apogee (m AGL)."""
        m = rocket.total_mass(t)
        while vz > 0:
            rho = np.interp(z, h_grid, rho_tab)
            mach = vz / np.interp(z, h_grid, sos_tab)
            cda = np.interp(mach, mach_tab, cd_tab) * a_body + brake_cd(deployment, mach) * a_brake
            a = -G - 0.5 * rho * cda * vz * abs(vz) / m
            if vz + a * dt <= 0:                    # last partial step
                return z + vz * vz / (-2 * a)
            z += vz * dt + 0.5 * a * dt * dt
            vz += a * dt
        return z

    def required_deployment(t, z, vz, target):
        """Bisection: constant deployment that makes the predicted apogee hit target."""
        if predict_apogee(t, z, vz, 0.0) <= target:
            return 0.0
        if predict_apogee(t, z, vz, 1.0) >= target:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if predict_apogee(t, z, vz, mid) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def controller(time, sampling_rate, state, state_history, observed_variables, air_brakes):
        z = state[2] - env.elevation
        vz = state[5]
        dt = 1.0 / sampling_rate
        dep = air_brakes.deployment_level

        if time < burnout + cfg["deploy_delay_after_burnout_s"]:
            new_dep = 0.0
        elif vz <= 0:                          # past apogee: retract
            new_dep = 0.0
        else:
            want = required_deployment(time, z, vz, cfg["target_apogee_m"])
            # servo can only move so fast
            new_dep = float(np.clip(want, dep - max_rate * dt, dep + max_rate * dt))
        pred = predict_apogee(time, z, vz, new_dep) if vz > 0 else z

        air_brakes.deployment_level = new_dep
        log.append((time, z, vz, new_dep, pred))
        return time, new_dep, pred

    return controller


# ----------------------------------------------------------------------------
# Simulation runs
# ----------------------------------------------------------------------------


def fly(params, base_dir, cfg, mode):
    """mode: 'none' (no brakes), 'control', or a float = fixed deployment level."""
    env, rocket, _, _, _, drag_clean = build_rocket(params, base_dir, verbose=False,
                                                    drag_scale=cfg.get("drag_scale", 1.0))
    log = []
    if mode != "none":
        if mode == "control":
            ctrl = make_controller(env, rocket, drag_clean, cfg, log)
        else:
            fixed = float(mode)
            burnout = rocket.motor.burn_out_time

            def ctrl(time, sampling_rate, state, state_history, obs, air_brakes):
                on = time >= burnout + cfg["deploy_delay_after_burnout_s"] and state[5] > 0
                air_brakes.deployment_level = fixed if on else 0.0
                log.append((time, state[2] - env.elevation, state[5],
                            air_brakes.deployment_level, np.nan))
                return time, air_brakes.deployment_level

        rocket.add_air_brakes(
            drag_coefficient_curve=lambda dep, mach: brake_cd(dep, mach),
            controller_function=ctrl,
            sampling_rate=cfg["controller_hz"],
            reference_area=flap_area(cfg),
            clamp=True,
            initial_observed_variables=[0, 0, 0],
            override_rocket_drag=False,
            name="Placeholder airbrakes",
        )
    fl_p = params["flight"]
    flight = Flight(rocket=rocket, environment=env, rail_length=fl_p["rail_length"],
                    inclination=min(fl_p["inclination"], 89.99), heading=fl_p["heading"],
                    terminate_on_apogee=True, max_time=60)
    return env, rocket, flight, np.array(log) if log else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("params", nargs="?", default="parameters.json")
    ap.add_argument("--target", type=float, help="target apogee, ft AGL")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    cfg = dict(AIRBRAKE)
    if args.target:
        cfg["target_apogee_m"] = args.target / M_TO_FT
    params_path = Path(args.params).resolve()
    base_dir = params_path.parent
    params = json.loads(params_path.read_text())
    target = cfg["target_apogee_m"]

    M2_TO_IN2 = (M_TO_FT * 12) ** 2
    print(f"Flap area {flap_area(cfg) * M2_TO_IN2:.2f} in²  "
          f"(body cross-section {np.pi * params['rocket']['radius'] ** 2 * M2_TO_IN2:.2f} in²)")

    # --- Calibrate the rocket drag so the no-brake apogee matches the reference
    ref_ft = cfg["baseline_apogee_ft"]
    if ref_ft is None:
        ref_ft = params.get("stored_results", {}).get("max_altitude")
        ref_ft = ref_ft * M_TO_FT if ref_ft else False
    cfg["drag_scale"] = 1.0
    if ref_ft:
        def no_brake_apogee_ft(scale):
            env_, _, f, _ = fly(params, base_dir, dict(cfg, drag_scale=scale), "none")
            return (f.apogee - env_.elevation) * M_TO_FT
        s0, a0 = 1.0, no_brake_apogee_ft(1.0)
        s1 = 1.0 + (a0 - ref_ft) / ref_ft * 3   # rough first guess
        a1 = no_brake_apogee_ft(s1)
        for _ in range(8):                      # secant iteration
            if abs(a1 - ref_ft) < 0.5 or a1 == a0:
                break
            s0, a0, s1 = s1, a1, s1 + (ref_ft - a1) * (s1 - s0) / (a1 - a0)
            a1 = no_brake_apogee_ft(s1)
        cfg["drag_scale"] = s1
        print(f"Drag calibration: Cd × {s1:.4f} -> no-brake apogee {a1:.1f} ft "
              f"(reference {ref_ft:.1f} ft)")

    env, rocket, base, _ = fly(params, base_dir, cfg, "none")
    _, _, ctl, log = fly(params, base_dir, cfg, "control")
    base_apo, ctl_apo = base.apogee - env.elevation, ctl.apogee - env.elevation

    levels = [0.25, 0.5, 0.75, 1.0]
    sweep = [(0.0, base_apo)]
    for lvl in levels:
        _, _, f, _ = fly(params, base_dir, cfg, lvl)
        sweep.append((lvl, f.apogee - env.elevation))
    sweep = np.array(sweep)

    # Simulation runs in SI; everything reported/plotted below is in feet
    target, base_apo, ctl_apo = target * M_TO_FT, base_apo * M_TO_FT, ctl_apo * M_TO_FT
    sweep[:, 1] *= M_TO_FT
    log[:, [1, 2, 4]] *= M_TO_FT

    print(f"\nNo brakes apogee:        {base_apo:7.1f} ft")
    print(f"Target apogee:           {target:7.1f} ft")
    print(f"With airbrakes apogee:   {ctl_apo:7.1f} ft  (error {ctl_apo - target:+.1f} ft)")
    print(f"Max deployment used:     {log[:, 3].max() * 100:5.0f} %")
    print("\nFixed-deployment sweep (brakes open from burnout to apogee):")
    for lvl, a in sweep:
        print(f"  {lvl * 100:5.0f} %  ->  {a:7.1f} ft  ({a - base_apo:+6.1f} ft)")

    # ------------------------------------------------------------------ plot
    blue, orange, gray, green, red = "#2563eb", "#ea580c", "#6b7280", "#16a34a", "#dc2626"
    plt.rcParams.update({"font.size": 22, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 26, "axes.labelsize": 24,
                         "legend.fontsize": 20, "xtick.labelsize": 20, "ytick.labelsize": 20,
                         "lines.linewidth": 3, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 4, figsize=(40, 11), constrained_layout=True)
    fig.suptitle(f"Placeholder airbrakes — target {target:.0f} ft, "
                 f"result {ctl_apo:.0f} ft (no brakes {base_apo:.0f} ft)",
                 fontsize=32, fontweight="bold")
    burnout = rocket.motor.burn_out_time

    ax = axs[0]
    t, z = fn_array(base.z)
    ax.plot(t, (z - env.elevation) * M_TO_FT, color=gray, lw=2, label=f"No brakes ({base_apo:.0f} ft)")
    t, z = fn_array(ctl.z)
    ax.plot(t, (z - env.elevation) * M_TO_FT, color=blue, lw=2, label=f"With airbrakes ({ctl_apo:.0f} ft)")
    ax.axhline(target, color=red, ls="--", lw=1.5, label=f"Target {target:.0f} ft")
    ax.axvline(burnout, color=gray, ls=":", lw=1)
    ax.set(title="Altitude (AGL)", xlabel="Time (s)", ylabel="Altitude (ft)", ylim=(0, None))
    ax.legend(loc="lower right")

    ax = axs[1]
    ax.plot(log[:, 0], log[:, 3] * 100, color=orange, lw=2, drawstyle="steps-post")
    ax.axvline(burnout, color=gray, ls=":", lw=1)
    ax.text(burnout, 95, " burnout", color=gray, va="top")
    ax.set(title=f"Airbrake deployment ({cfg['controller_hz']} Hz controller)",
           xlabel="Time (s)", ylabel="Deployment (%)", ylim=(-3, 103))

    ax = axs[2]
    m = log[:, 0] >= burnout
    ax.plot(log[m, 0], log[m, 4], color=green, lw=2, label="Predicted apogee (in flight)")
    ax.axhline(target, color=red, ls="--", lw=1.5, label="Target")
    ax.axhline(ctl_apo, color=blue, ls=":", lw=1.5, label="Actual apogee")
    ax.set(title="Controller's apogee prediction", xlabel="Time (s)", ylabel="Altitude (ft)")
    ax.legend(loc="upper right")

    ax = axs[3]
    ax.plot(sweep[:, 0] * 100, sweep[:, 1], "o-", color=blue, lw=2)
    for lvl, a in sweep:
        ax.annotate(f"{a:.0f} ft", (lvl * 100, a), textcoords="offset points",
                    xytext=(8, 8), ha="left")
    ax.set_xlim(-8, 115)
    ax.margins(y=0.12)
    ax.axhline(target, color=red, ls="--", lw=1.5, label="Target")
    ax.set(title="Authority: apogee vs fixed deployment", xlabel="Deployment held after burnout (%)",
           ylabel="Apogee (ft)")
    ax.legend(loc="upper right")
    ax.text(0.02, 0.04, f"{cfg['n_flaps']} flaps × {cfg['flap_area_each_m2'] / 0.0254**2:.2f} in² "
            f"(Cd {cfg['cd_full']} placeholder)\nRocket Cd × {cfg['drag_scale']:.3f} (calibrated)",
            transform=ax.transAxes, color=gray)

    out = base_dir / "airbrakes_results.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved figure -> {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()