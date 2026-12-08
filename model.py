"""Steady-state nonisothermal packed-bed model; units: kmol, s, m³, K, atm, kJ."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

SPECIES = ("ethylbenzene", "styrene", "hydrogen", "benzene", "ethylene",
           "toluene", "methane", "steam")
CP = np.array([299., 273., 30., 201., 90., 249., 68., 40.])  # kJ/(kmol K)
NU = np.array([[-1,-1,-1],[1,0,0],[1,0,-1],[0,1,0],[0,1,0],[0,0,1],[0,0,1],[0,0,0]])
DH_REF = np.array([118000., 105200., -53900.])  # kJ/kmol
DCP = CP @ NU
ELEMENTS = np.array([[8,8,0,6,2,7,1,0],[10,8,2,6,4,8,4,2],[0,0,0,0,0,0,0,1]])

@dataclass(frozen=True)
class Parameters:
    inlet_temperature: float = 930.
    steam_ratio: float = 14.5
    volume: float = 10.
    pressure: float = 2.4
    ethylbenzene_feed: float = 0.00344
    pellet_density: float = 2137.
    porosity: float = 0.4
    ua: float = 0.  # kJ/(m³ s K); heated case: 100/60
    heating_temperature: float = 1000.
    reference_temperature: float = 298.15

def equilibrium_constant(T):
    return np.exp(-17.34 - 13020/T + 5.051*np.log(T) +
                  ((-2.314e-10*T + 1.302e-6)*T - 4.931e-3)*T)

def simulate(p=Parameters(), points=501, rtol=1e-9):
    """Returns volume, flows, temperature, conversion, yield, selectivity and heat duty."""
    if p.inlet_temperature <= 0 or p.steam_ratio < 0 or p.volume <= 0 or p.pressure <= 0:
        raise ValueError("Invalid operating conditions.")
    f0 = np.zeros(8)
    f0[0] = p.ethylbenzene_feed
    f0[-1] = p.steam_ratio * f0[0]
    rhob = p.pellet_density * (1-p.porosity)
    def rhs(v, z):
        f = f0 + NU @ z[:3]
        T = z[3]
        eb, st, h2 = p.pressure*f[:3]/f.sum()
        rates = rhob*np.array([
            np.exp(-0.08539-10925/T)*(eb-st*h2/equilibrium_constant(T)),
            np.exp(13.2392-25000/T)*eb,
            np.exp(0.2961-11000/T)*eb*h2])
        dh = DH_REF + DCP*(T-p.reference_temperature)
        q = p.ua*(p.heating_temperature-T)
        return np.r_[rates, (q-rates@dh)/(f@CP), q]
    v = np.linspace(0,p.volume,points)
    sol = solve_ivp(rhs, (0,p.volume), [0.,0.,0.,p.inlet_temperature,0.],
                    method="LSODA", t_eval=v, rtol=rtol, atol=[1e-12]*3+[1e-7,1e-7])
    if not sol.success:
        raise RuntimeError(sol.message)
    f = f0[:,None] + NU @ sol.y[:3]
    byproducts = f[3]+f[5]
    selectivity = np.divide(f[1], byproducts, out=np.full_like(v, np.nan), where=byproducts>0)
    # Sensible enthalpy change plus net reaction enthalpy = heat supplied.
    enthalpy_change = DH_REF @ sol.y[:3] + (CP @ f)*(sol.y[3]-p.reference_temperature) - (CP@f0)*(p.inlet_temperature-p.reference_temperature)
    residual = enthalpy_change-sol.y[4]
    return dict(volume=v, flows=f, temperature=sol.y[3], conversion=1-f[0]/f0[0],
                yield_st=f[1]/f0[0], selectivity=selectivity, heat_duty=sol.y[4],
                energy_residual=residual, element_residual=ELEMENTS@(f-f0[:,None]))

def validate(result):
    assert np.min(result["flows"]) >= -1e-9, "Negative molar flow"
    assert np.max(np.abs(result["element_residual"])) < 1e-9, "Element imbalance"
    assert np.max(np.abs(result["energy_residual"])) < 1e-3, "Energy imbalance (kW)"
    assert np.min(result["temperature"]) > 0, "Nonphysical temperature"
    assert np.all((result["conversion"] >= -1e-8) & (result["conversion"] <= 1+1e-8))
