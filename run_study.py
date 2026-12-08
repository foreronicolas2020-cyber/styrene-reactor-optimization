"""Reproduce case results, bounded optimization and figures."""
from dataclasses import replace
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from model import Parameters, simulate, validate, SPECIES

OUTPUT = Path(__file__).parent / "results"

def optimize(base, field, bounds):
    grid = np.linspace(*bounds, 101)
    def objective(x):
        return simulate(replace(base, **{field:float(x)}), points=2)["flows"][1,-1]
    values = np.array([objective(x) for x in grid])
    candidates = [(grid[0], values[0]), (grid[-1],values[-1])]
    for i in range(1,len(grid)-1):
        if values[i]>=values[i-1] and values[i]>=values[i+1]:
            fit=minimize_scalar(lambda x:-objective(x), bounds=(grid[i-1],grid[i+1]), method="bounded")
            candidates.append((fit.x,-fit.fun))
    best=max(candidates,key=lambda a:a[1])
    return best[0], grid, values

def main():
    OUTPUT.mkdir(exist_ok=True)
    base = Parameters()
    d = replace(base,steam_ratio=58)
    e = replace(base,inlet_temperature=900)
    h = replace(base,steam_ratio=20,ua=100/60)
    td, xd, yd = optimize(d,"inlet_temperature",(700,1300))
    re, xe, ye = optimize(e,"steam_ratio",(0,200))
    th, xh, yh = optimize(h,"inlet_temperature",(550,1150))
    cases = [(f"adiabatic_{t}K",replace(base,inlet_temperature=t)) for t in [800,930,1100]]
    cases += [("temperature_optimum",replace(d,inlet_temperature=td)),("steam_optimum",replace(e,steam_ratio=re)),("heated_optimum",replace(h,inlet_temperature=th))]
    fields=["case","inlet_temperature_K","steam_ratio","styrene_mol_s","benzene_mol_s","toluene_mol_s","outlet_temperature_K","conversion","yield_st","selectivity","heat_duty_kW"]
    with (OUTPUT/"case_summary.csv").open("w",newline="") as fh:
        writer=csv.writer(fh);writer.writerow(fields)
        for name,p in cases:
            res=simulate(p);validate(res)
            f=res["flows"][:,-1]
            row=[name,p.inlet_temperature,p.steam_ratio,1000*f[1],1000*f[3],1000*f[5],res["temperature"][-1],res["conversion"][-1],res["yield_st"][-1],res["selectivity"][-1],res["heat_duty"][-1]]
            writer.writerow(row); print(name, f"styrene={1000*f[1]:.5f} mol/s, T={res['temperature'][-1]:.2f} K")
    res=simulate(cases[-1][1]);f=res["flows"];v=res["volume"]
    data=np.column_stack([v, f.T*1000,res["temperature"],res["conversion"],res["yield_st"],res["selectivity"],res["heat_duty"]])
    np.savetxt(OUTPUT/"heated_profile.csv",data,delimiter=",",comments="",header="volume_m3,"+",".join(s+"_mol_s" for s in SPECIES)+",temperature_K,conversion,yield_st,selectivity,heat_duty_kW")
    fig,ax=plt.subplots(2,3,figsize=(15,8.5),layout="constrained")
    fig.suptitle("Styrene reactor | Optimization and heated reactor profiles",fontweight="bold",fontsize=15)
    for a,x,y,xopt,label,title,params,field in [
        (ax[0,0],xd,yd,td,"Inlet temperature (K)","Adiabatic | steam/EB = 58",d,"inlet_temperature"),
        (ax[0,1],xe,ye,re,"Steam/EB ratio","Adiabatic | inlet = 900 K",e,"steam_ratio"),
        (ax[0,2],xh,yh,th,"Inlet temperature (K)","Heated | steam/EB = 20",h,"inlet_temperature")]:
        a.plot(x,y*1000,lw=2.2,color="#17688e"); val=simulate(replace(params,**{field:xopt}),points=2)["flows"][1,-1]*1000
        a.scatter(xopt,val,color="#d17b20",zorder=3);a.annotate(f"Optimum: {xopt:.2f}",(xopt,val),xytext=(8,-22),textcoords="offset points",fontsize=9)
        a.set(xlabel=label,ylabel="Styrene (mol/s)",title=title)
    for i,n in enumerate(SPECIES[:-1]):
        ax[1,0].plot(v,1000*f[i],label=n,lw=2)
    ax[1,0].set(xlabel="Bed volume (m³)",ylabel="Molar flow (mol/s)",title="Species profiles (steam omitted)")
    ax[1,0].legend(fontsize=8,ncol=2,frameon=False)
    ax[1,1].plot(v,res["selectivity"],lw=2.2,color="#7349a0");ax[1,1].set(xlabel="Bed volume (m³)",ylabel="Styrene/(benzene + toluene)",title="Overall selectivity")
    ax[1,2].plot(v,res["temperature"],lw=2.2,color="#ca6640");ax[1,2].axhline(1000,ls="--",color="#777",label="Heating medium");ax[1,2].set(xlabel="Bed volume (m³)",ylabel="Temperature (K)",title="Thermal profile");ax[1,2].legend(frameon=False)
    for a in ax.flat:
        a.grid(alpha=.25);a.spines[["top","right"]].set_visible(False)
    fig.savefig(OUTPUT/"optimization.png",dpi=170)
    with plt.rc_context({"svg.fonttype":"none"}):
        fig.savefig(OUTPUT/"optimization.svg")
    plt.close(fig)

if __name__ == "__main__":
    main()
