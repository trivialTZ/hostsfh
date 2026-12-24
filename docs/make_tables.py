"""Print the table of published delay-time distributions for docs/dtds.md."""
from hostsfh import presets


def error(plus, minus, digits=2):
    if plus == minus:
        return f"± {plus:.{digits}f}"
    return f"+{plus:.{digits}f} −{minus:.{digits}f}"


print("| Name | Slope | Onset | Supernovae per formed 1000 Msun | IMF | Measured in | Source |")
print("|---|---|---|---|---|---|---|")
for name, p in presets().items():
    # Errors are stored as (minus, plus) of the power; the table shows the slope, minus the power.
    number = (f"{1e3 * p['sn_per_msun']:.1f} "
              f"{error(1e3 * p['sn_per_msun_err'][1], 1e3 * p['sn_per_msun_err'][0], 1)}"
              if "sn_per_msun" in p else "shape only")
    onset = f"{1e3 * p['min_delay_gyr']:.0f} Myr" + (
        " (fitted)" if "min_delay_gyr_err" in p else "")
    slope = f"−{p['power']:.2f} {error(*p['power_err'])}"
    print(f"| `{name}` | {slope} | {onset} | {number} | {p['imf']} | {p['environment']} | "
          f"[{p['reference']}](https://doi.org/{p['doi']}) |")
