# %%
# imports
import os
import numpy as np
import matplotlib.pyplot as plt
# import scipy.io as sio # --- not used in here, but within imports
import pandas as pd
from scipy import stats

# %%
# import needed `WISDEM` modules
import openmdao.api as om
import wisdem.drivetrainse.drive_components as dc
# main colors
from Drive4Wind.post_processing import color_schemes
loc_clr_scheme_m4w = color_schemes.loc_clr_scheme_m4w
clrs_m4w = color_schemes.read_color_scheme(loc_clr_scheme_m4w)

#%%[markdown]¨
# # Plot bearing empirical data
# - using `MainBearing_withDerivatives` WISDEM component
# - mass plot w/o housing_factor multiplied is saved as `*_woHouseFac`.
# -- while mass with factor is saved as '*' (no suffix)
# ===============================================================

#%%
# file paths
results_dir = "00_results"
script_dir = os.path.dirname(os.path.abspath(__file__))
results_path = os.path.join(script_dir, results_dir)
os.makedirs(results_path, exist_ok=True)

#%%
# MainBearing class from WISDEM
# - define as openmdao problem group
mbProb = om.Problem(reports=False)
mbProb.model = om.Group()
mbProb.model.add_subsystem(
    "mb", dc.MainBearing_withDerivatives(),
    promotes=['*']
)
# setup
mbProb.setup()
# - define inputs, which remain constant
mbProb["mb_e"] = 0.4

# - define param vary
nParams = 26 # test = 3; final = 51
diaList = np.linspace(0.0,5.0,nParams); nDia = nParams
mbList = ["CARB", "CRB", "SRB", "TRB", "TRB2"]; nMBs = len(mbList)

# TODO define dict to store
mbData = {}
myzeros = np.zeros(diaList.shape)
N_to_kN = 1e-3

#%%
for mb in mbList:
    # init to zeros
    mbData[mb] = {}
    # mbData[mb]["mass"] = myzeros
    # mbData[mb]["Cr"] = myzeros
    # input mb type
    mbProb["bearing_type"] = str(mb)
    # input dia
    mass = np.copy( myzeros )
    Cr = np.copy( myzeros )
    fw = np.copy( myzeros )

    for iDia in range(len(diaList)):
        mbProb["D_shaft"] = diaList[iDia]
        # compute
        mbProb.run_model()
        # store values
        mass[iDia] = mbProb["mb_mass"][0]
        Cr[iDia] = mbProb["mb_Cr"][0] * N_to_kN # N to kN
        fw[iDia] = mbProb["face_width"][0]
    
    mbData[mb]["mass"] = mass
    mbData[mb]["Cr"] = Cr
    mbData[mb]["width"] = fw

# %% # Plotting options
clrsList = [
    clrs_m4w['Dark_Blue'],
    clrs_m4w['Aqua'],
    clrs_m4w['Dark_Green'],
    clrs_m4w['Light_Green'],
    clrs_m4w['Red']
    ]
mrkerList = ['.','o','x','+','*']

# -------------------------
# Journal polish: plot rc params
params_plot_rc = {
        "font.size": 24,
        "axes.labelsize": 24,
        "legend.fontsize": 24, # 16 for pdf of `var_with_iter` plot
        "lines.linewidth": 3,
        "lines.markersize": 8,
    }
plt.rcParams.update( params_plot_rc )
# grid shape
gridspec = (1,2) # TODO to vary plot: side-side (1,2) or top-down (2,1)
figsize = tuple( [8*x for x in gridspec[::-1] ] )
# - tall fig
tall_fig = False
if gridspec[0] > gridspec[1]:
    gs_ax2 = [1,0]
    tall_fig = True
# - wide fig
else: gs_ax2 = [0,1]

#%% # plt plot
fig = plt.figure(figsize=figsize)
gs = fig.add_gridspec(*gridspec, hspace=0.2)#, wspace=0.25)
# create axis ONCE before loop
ax1 = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[*gs_ax2])

for mbType, clr, mrkr in zip(mbList, clrsList, mrkerList):
    thisMBdata = mbData[ mbType ]
    # Mass plot
    thisMass = thisMBdata['mass'] / 1e3
    ax1.plot(
        diaList,
        thisMass,
        color= clr,
        marker=mrkr,
        zorder=1,
        label=mbType
        )
    # Cr plot
    thisCr = thisMBdata['Cr'] / 1e3
    ax2.plot(
        diaList,
        thisCr,
        color= clr,
        marker=mrkr,
        zorder=1,
        label=mbType
        )

# 1 Axis Formatting
# ax1.set_xlabel(r'$D\ \mathrm{[m]}$')
ax1.set_title(r'$m\ \mathrm{[t]}$')
if not tall_fig: ax1.set_xlabel(r'$D\ \mathrm{[m]}$')
ax1.grid(True)
ax1.legend(loc='upper left')
# 2 Axis Formatting
ax2.set_xlabel(r'$D\ \mathrm{[m]}$')
ax2.set_title(r'$C\ \mathrm{[MN]}$')
ax2.grid(True)
# ax2.set_xticks( np.arange(0,6) )
ax2.legend(loc='upper left')
# Final
# plt.tight_layout()
# Save
plot_path = os.path.join(results_path, "mb_m&Cr_wide.pdf")
# plt.savefig(plot_path) # NOTE: saved, so don't change now 
# Show
plt.show()
# ==========================================================

# %%[markdown]
# ===========================================
# ===========================================
#      tiliting stiffness fit for TRB2
# ===========================================
# ===========================================
#%%
bearing_rotatStiff_csv = os.path.join(
    os.path.abspath(__file__), os.pardir,os.pardir,
    "bearing_database", "TRB_with_rotat_stiffness-clean.csv"
)
df_trb = pd.read_csv( bearing_rotatStiff_csv )

# %%[markdown]
# Plot the database
#%%
# plot the trends
plt.figure(figsize=(8,6))

plt.scatter(
    df_trb["d"],
    df_trb["k_yy"],
    s=80,
    label=r"$k_{yy}$",
    color="blue"
)

plt.scatter(
    df_trb["d"],
    df_trb["k_zz"],
    s=80,
    label=r"$k_{zz}$",
    color="red"
)

plt.yscale("log")

plt.xlabel("D [mm]")
plt.ylabel(r"$k_{\theta}$"+" [Nm/rad]")
plt.title("Database of TRB2 tilting stiffness")
plt.grid(True, which="both", alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()

# -- save plot
loc_save_plot_bearing_rotatStiff = os.path.join(
    os.path.dirname(os.path.abspath(bearing_rotatStiff_csv)),
    "plot_rotat_stiff.png")
# plt.savefig(loc_save_plot_bearing_rotatStiff) # TODO 
# --
plt.show()

# %%[markdown]
# fit the trends (of tilting stiffness) to bearing diameter (`d`) with `linregress`
#%%
from scipy.stats import linregress

def fit_stiffness(df):

    x = np.log(df["d"])

    model = {}

    for col in ["k_yy", "k_zz"]:

        y = np.log(df[col])

        slope, intercept, r_value, _, _ = linregress(
            x,
            y
        )

        model[col] = {
            "a": np.exp(intercept),
            "b": slope,
            "r2": r_value**2
        }

    return model

def evaluate_stiffness(model, d):

    return {
        "k_yy":
            model["k_yy"]["a"] * d**model["k_yy"]["b"],

        "k_zz":
           model["k_zz"]["a"] * d**model["k_zz"]["b"]
    }

model = fit_stiffness(df_trb)

for key in ["k_yy", "k_zz"]:

    a = model[key]["a"]
    b = model[key]["b"]
    r2 = model[key]["r2"]

    print(
        f"{key}: "
        f"{a:.4e} * d^{b:.4f} "
        f"(R² = {r2:.4f})"
    )

# %%[markdown]
# test the fit
#%%
sample_MB_large_dia = {
    "d": 3406.783,
    "k_yy": 4.e12,
    "k_zz": 2.72e12
}

d_test = sample_MB_large_dia["d"]

pred = evaluate_stiffness(
    model,
    d_test
)

print(f"\nd = {d_test}")

for col in ["k_yy","k_zz"]:

    actual = sample_MB_large_dia[col]

    error = (
        100
        * (pred[col] - actual)
        / actual
    )

    print(
        f"{col}: ",
        f"actual={actual:.3e}",
        f"pred={pred[col]:.3e}",
        f"err={error:+.2f}"
    )

print(f"-- PREDICTED k_tilt: {pred["k_yy"]} @ diameter: {d_test}")

d_grid = np.linspace(
    df_trb["d"].min(),
    df_trb["d"].max(),
    500
)

pred_yy = (
    model["k_yy"]["a"]
    * d_grid**model["k_yy"]["b"]
)

pred_zz = (
    model["k_zz"]["a"]
    * d_grid**model["k_zz"]["b"]
)
#%%[markdown]
# plot the fit
#%%
plot_yANDz_stiffnesses = False # TODO: False (only 'y', in WES-26 paper), True (y,z)
startIdx4plot = 0 # TODO: user defined; saved plot with 0

if plot_yANDz_stiffnesses:
    clr_yy = 'black'
    clr_yy_line = "blue"
    label_scat_yy = r"$k_{yy}$"+" data"
    label_pred_yy = r"$k_{yy}$"+" fit"
    plot_name = "plot_fit_rotat_stiff_XY" # NOTE: .png added later
else:
    clr_yy = 'black'
    clr_yy_line = "#00FF00"
    label_scat_yy = 'Database'
    label_pred_yy = "Model prediction"
    plot_name = "plot_fit_rotat_stiff" # NOTE: .png added later

# plot
plt.figure(figsize=(10,8))
# yy
plt.scatter(
    df_trb["d"][startIdx4plot:],    
    df_trb["k_yy"][startIdx4plot:], 
    s=200,
    color=clr_yy,
    marker="x",
    label = label_scat_yy
)

if plot_yANDz_stiffnesses:
    plt.scatter(
        df_trb["d"][startIdx4plot:],
        df_trb["k_zz"][startIdx4plot:], 
        s=200,
        c="black",
        marker="o",
        label = r"$k_{zz}$"+" data"
    )

plt.plot(
    d_grid,
    pred_yy,
    "-",
    color=clr_yy_line,
    lw=5.0,
    label = label_pred_yy
)

if plot_yANDz_stiffnesses:
    plt.plot(
        d_grid,
        pred_zz,
        c="red",
        lw=5.0,
        label = r"$k_{zz}$"+" fit"
    )

plt.yscale("log")

if plot_yANDz_stiffnesses:
    plt.title(
        "Power-law fit of TRB2 tilting stiffness"
    )
else:
    plt.title(
        f"Power-law fit of TRB2 tilting stiffness \n R²={model['k_yy']['r2']:.3f}"
    )

plt.xlabel("D [mm]")
plt.ylabel(r"$k_{\theta}$"+" [Nm/rad]")
plt.grid(True, which="both", alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
# -- save plot
loc_save_plot_bearing_rotatStiff_fit = os.path.join(
    os.path.dirname(os.path.abspath(bearing_rotatStiff_csv)),
    plot_name + ".png")
# plt.savefig(loc_save_plot_bearing_rotatStiff_fit) # TODO 
# --
plt.show()

# %%
# ==================== NEW mutli-variate ========================
# NOTE:
# 1. uses (d,D,B,C,C0 → k_yy), so csv needs all the first arguments
# 2. model uses sklearn, from the 'base' environment, so much be activated

import sys
use_base = input("Are you using the 'base' venv with 'sklearn' installed? [y/N]: ")
if use_base.strip().lower() not in ("y", "yes"):
    print("Please activate the 'base' environment with sklearn installed and rerun.")
    sys.exit('exit')

try:
    from sklearn.linear_model import LinearRegression
except ImportError:
    print("sklearn is not available. Please activate the 'base' environment with sklearn installed.")
    sys.exit('exit')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#%%
bearing_rotatStiff_csv = os.path.join(
    os.path.abspath(__file__), os.pardir,os.pardir,
    "bearing_database", "TRB_with_rotat_stiffness.csv"
)
df_trb = pd.read_csv( bearing_rotatStiff_csv )

#%%

def fit_log_model(df, target):

    X = np.column_stack(
        [
            np.log(df["d"]),            # inner diameter
            np.log(df["D"]),            # outer diameter
            np.log(df["B"]),            # width
            np.log(df["C_kN"]),         # (Cr) dynamic load capacity
            np.log(df["C0_kN"] + 1e-6), # (C0) static load capacity
        ]
    )

    y = np.log(df[target])

    reg = LinearRegression()
    reg.fit(X, y)

    return {
        "intercept": reg.intercept_,
        "coef": reg.coef_,
        "r2": reg.score(X, y),
        "target": target,
    }

def evaluate_model(
    model,
    d,
    D,
    B,
    C_kN,
    C0_kN,
):

    x = np.array(
        [
            np.log(d),
            np.log(D),
            np.log(B),
            np.log(C_kN),
            np.log(C0_kN + 1e-6),
        ]
    )

    log_y = (
        model["intercept"]
        + np.dot(model["coef"], x)
    )

    return np.exp(log_y)

def print_model(model):

    c = model["coef"]

    print(f"\nTarget: {model['target']}")
    print(f"R² = {model['r2']:.5f}")

    print(
        (
            "y = exp({:.4f}) "
            "* d^{:.4f}"
            "* D^{:.4f}"
            "* B^{:.4f}"
            "* C^{:.4f}"
            "* C0^{:.4f}"
        ).format(
            model["intercept"],
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
        )
    )

# ====== testing =======

mass_model = fit_log_model(
    df_trb,
    "mass_kg"
)
print_model(mass_model)

C_model = fit_log_model(
    df_trb,
    "C_kN"
)
print_model(C_model)

kyy_model = fit_log_model(
    df_trb,
    "k_yy"
)
print_model(kyy_model)

test_col = df_trb.iloc[0]
evaluate_model(
    kyy_model,
    d=test_col["d"],
    D=test_col["D"],
    B=test_col["B"],
    C_kN=test_col["C_kN"],
    C0_kN=test_col["C0_kN"]
)

from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_percentage_error

def loo_error(df, target):

    loo = LeaveOneOut()

    errors = []

    for train, test in loo.split(df):

        df_train = df.iloc[train]
        df_test = df.iloc[test]

        model = fit_log_model(
            df_train,
            target,
        )

        pred = evaluate_model(
            model,
            df_test["d"].values[0],
            df_test["D"].values[0],
            df_test["B"].values[0],
            df_test["C_kN"].values[0],
            df_test["C0_kN"].values[0],
        )

        actual = df_test[target].values[0]

        errors.append(
            abs(pred-actual)/actual
        )

    return 100*np.mean(errors)

print(
    "kyy CV error = ",
    loo_error(df_trb,"k_yy"),
    "%"
)


# %%
# sort for plotting
df_plot = df_trb.sort_values("d")

pred = []

for _, row in df_plot.iterrows():

    pred.append(
        evaluate_model(
            kyy_model,
            row["d"],
            row["D"],
            row["B"],
            row["C_kN"],
            row["C0_kN"],
        )
    )

pred = np.asarray(pred)

#%%
# plot true and predictions

plt.figure(figsize=(5,4))
# actual values
plt.scatter(
    df_plot["d"],
    df_plot["k_yy"],
    s=80,
    color='orange',
    label="Database"
)

# fitted values
plt.plot(
    df_plot["d"],
    pred,
    "-o",
    lw=2,
    label="Model prediction"
)

plt.yscale("log")

plt.xlabel("D [mm]")
plt.ylabel(r"$k_{\theta}$ [Nm/rad]")

plt.title(
    f"Multivariable fit\nR²={kyy_model['r2']:.3f}"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
# -- save plot
loc_plot_mb_k_theta_multivariate = os.path.join(
    os.path.dirname(os.path.abspath(bearing_rotatStiff_csv)),
    "plot_fit_rotat_stiff_multivariate.png")
# plt.savefig(loc_plot_mb_k_theta_multivariate) # TODO 
# --
plt.show()

#%%[markdown]
# # Uncertainty in MB `Cr` for `RBDO`
# ==================================================================
# ==================================================================

#%%
# setup

bearing_type = "TRB2" # TODO: user defined: TRB2 or SRB

mbClass = dc.MainBearing_withDerivatives()
allMBprops = mbClass.BEARINGS

mbProps = allMBprops[ bearing_type ]


c = float(mbProps["c"])
m = float(mbProps["m"])

# ------------------------------------------------------------
# ============ 2015_Guo TRB2 Cr and X_Cr =====================
# ------------------------------------------------------------

path_guo_trb2 = os.path.join(
    os.path.dirname(os.path.abspath(bearing_rotatStiff_csv)),
    f"2015_Guo_{bearing_type}_bore1m_Cr.csv")

df = pd.read_csv(path_guo_trb2)

# ------------------------------------------------------------
# Empirical relation shown in the figure:
# C_emp(D) = 6579.9 D^0.8592
# ------------------------------------------------------------

df["C_emp_kN"] = c * (df["d"]/1e3)**m

df["X_Cr"] = df["C_kN"] / df["C_emp_kN"]

# Lognormal model for multiplicative model error
log_x = np.log(df["X_Cr"].to_numpy())
mu_ln = log_x.mean()
sigma_ln = log_x.std(ddof=1)

mean_xcr = np.exp(mu_ln + 0.5*sigma_ln**2)
std_xcr = np.sqrt(
    (np.exp(sigma_ln**2)-1)
    * np.exp(2*mu_ln + sigma_ln**2)
)
cov_xcr = std_xcr / mean_xcr

# ------------------------------------------------------------
# Verification plot: detected points over original image
# ------------------------------------------------------------
"""
fig, ax = plt.subplots(figsize=(12, 7))
ax.imshow(img)
ax.scatter(xp, yp, facecolors="none", edgecolors="red", s=100, linewidths=1.2)
for n, xx, yy in zip(df["number"], xp, yp):
    ax.text(xx+5, yy-5, str(n), fontsize=7, color="red")
ax.set_xlim(x0-20, x1+20)
ax.set_ylim(y_bottom+20, y_top-20)
ax.axis("off")
plt.show()

print(f"Detected {len(df)} blue measured points.")
print(f"CSV: {csv_path}")
print(f"Calibration CSV: {calib_path}")
print()
"""
print("TRB2 empirical relation:")
print("  C_emp(D) = 6579.9 * D^0.8592")
print()
print("Multiplicative uncertainty:")
print(f"  ln(X_Cr) ~ Normal(mu={mu_ln:.5f}, sigma={sigma_ln:.5f})")
print(f"  mean(X_Cr) = {mean_xcr:.5f}")
print(f"  std(X_Cr)  = {std_xcr:.5f}")
print(f"  CoV(X_Cr)  = {cov_xcr:.5f}")
print()
print(df[["number", "d", "C_kN", "X_Cr"]].round(4).to_string(index=False))

# %%[markdown]
# ### Uncertainty in Cr of the chosen bearing
# %%

str_plot = f"plot_Guo{bearing_type}_mb_Cr_LogNormal_fit"

# ---------------------------------------------------
# Load database
# ---------------------------------------------------

# df = df_trb # TODO: if True: str_plot = plot_mb_Cr_LogNormal_fit

# ---------------------------------------------------
# Inputs
# ---------------------------------------------------

d_m = df["d"].values / 1000.0      # mm -> m
C_actual = df["C_kN"].values       # kN

# ---------------------------------------------------
# Empirical fit from plot
# ---------------------------------------------------

C_fit = c * d_m**m
df["C_emp_kN"] = C_fit

# ---------------------------------------------------
# Residual uncertainty factor
# ---------------------------------------------------

X_Cr = C_actual / C_fit
df["X_Cr"] = X_Cr

# ---------------------------------------------------
# Statistics
# ---------------------------------------------------

mu = np.mean(X_Cr)
sigma = np.std(X_Cr, ddof=1)
cov = sigma / mu

print("\nX_Cr statistics")
print("----------------")
print(f"mean = {mu:.4f}")
print(f"std  = {sigma:.4f}")
print(f"cov  = {cov:.4f}")

# ---------------------------------------------------
# Fit LogNormal
# ---------------------------------------------------

shape, loc, scale = stats.lognorm.fit(
    X_Cr,
    floc=0.0
)

print("\nLogNormal fit")
print("-------------")
print(f"shape = {shape:.6f}")
print(f"loc   = {loc:.6f}")
print(f"scale = {scale:.6f}")

# ---------------------------------------------------
# Plot
# ---------------------------------------------------

# -------------------------
# options: Journal polish
# plot rc params
params_plot_rc = {
        "font.size": 24,
        "axes.labelsize": 24,
        "legend.fontsize": 24, # 16 for pdf of `var_with_iter` plot
        "lines.linewidth": 4,
        "lines.markersize": 6,
    }
plt.rcParams.update( params_plot_rc )
# -------------------------


fig, axes = plt.subplots(
    1, 2,
    figsize=(15,7)
)

plt.suptitle(
    f"{bearing_type} dynamic load capacity: uncertainty quantification",
    # fontsize=16,
    y=0.95
    )

# ===================================================
# Histogram + fitted LogNormal
# ===================================================

ax = axes[0]

ax.hist(
    X_Cr,
    bins='auto',
    density=True,
    alpha=0.6,
    edgecolor='k',
    label="Uncertainty"
)

x_pdf = np.linspace(
    0.5*X_Cr.min(),
    1.5*X_Cr.max(),
    500
)

pdf_fit = stats.lognorm.pdf(
    x_pdf,
    shape,
    loc=loc,
    scale=scale
)

ax.plot(
    x_pdf,
    pdf_fit,
    'r-',
    # linewidth=3,
    label='Fit'
)

ax.axvline(
    mu,
    color='black',
    linestyle='--',
    # linewidth=3.0,
    label=f'Mean={mu:.2f},\n Std={sigma:.2f}'
)

ax.set_xlabel( r'$\chi_{Cr}$' )
ax.set_ylabel("PDF")
ax.set_title("LogNormal fit") # Residual Factor Distribution
ax.legend(loc="upper right")

# ===================================================
# Check Gaussianity in log-space
# ===================================================

ax = axes[1]

logX = np.log(X_Cr)

ax.hist(
    logX,
    bins=8,#'auto',
    density=True,
    alpha=0.6,
    edgecolor='k',
    # label="Uncertainty"
)

mu_log, sigma_log = stats.norm.fit(logX)

x_log = np.linspace(
    logX.min()*1.1,
    logX.max()*1.1,
    500
)

pdf_norm = stats.norm.pdf(
    x_log,
    mu_log,
    sigma_log
)

ax.plot(
    x_log,
    pdf_norm,
    'r-',
    # linewidth=3,
    # label='Fit'
)

ax.set_xlabel(r"$\log( \chi_{Cr} )$")
ax.set_ylabel("PDF")
ax.set_title("Log-Space Normal fit")
ax.legend(loc="upper right")

plt.tight_layout()

loc_plot_mb_Cr_random = os.path.join(
    os.path.dirname(os.path.abspath(bearing_rotatStiff_csv)),
    str_plot+".png")
# plt.savefig(loc_plot_mb_Cr_random) # TODO 

plt.show()

print(f"X_Cr ~ LogNormal(mean={mu:.3f}, std={sigma:.3f})")

# %%
# residual-vs-bore plot
# - recommended for the paper, iff nice looking and insightful

str_plot_XCrVSd = f"plot_Guo{bearing_type}_XCr_vs_d"

plt.figure(figsize=(8.5,8))

plt.scatter(
    d_m, X_Cr,
    s=80,
    label="Uncertainty"
    )

plt.axhline(
    mu,
    label="Mean",
    color="red",
    linestyle="--"
)

plt.xlabel("Bore diameter (D) [m]")
plt.ylabel(r"$\chi_{Cr}$"+" [-]")
plt.title( f"{bearing_type}: uncertainty vs. bore diameter",
          y=1.05 )
plt.legend()
plt.grid(True)

loc_plot_mb_XCr_vs_d = os.path.join(
    os.path.dirname(os.path.abspath(bearing_rotatStiff_csv)),
    str_plot_XCrVSd+".png")
# plt.savefig( loc_plot_mb_XCr_vs_d ) # TODO 

plt.show()

# %%
