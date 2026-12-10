# %% [markdown]
# _bismillahi ArRahman ArRaheem_
# # `script` to validate analytical bearing loads with `pyFrame3DD`
#
# ### TODO:
# 1. 

# %%
# imports
import os
import time
import numpy as np
import matplotlib.pyplot as plt
# import scipy.io as sio # --- not used in here, but within imports
import csv
import pandas as pd
from scipy import stats

# %%
# import needed `WISDEM` modules
import openmdao.api as om

import wisdem.drivetrainse.drive_structure as ds
import wisdem.drivetrainse.drive_components as dc

from wisdem.commonse.utilities import get_recorder_results, mainshaft_loads_from_mat_to_dict, load_all_mat_to_dict, pdf_norm_int_using_cdf, bin_counting_of_load, compute_LRD, compute_LRD_matrix_vectorized
from wisdem.commonse.fileIO import var_df2dict
from Drive4Wind.utilities import utilities_drivetrain as utilsDT
from Drive4Wind.post_processing import analyseWTLoads, color_schemes
from Drive4Wind.utilities import funcs_errors

# Define plotting options
loc_clr_scheme_m4w = color_schemes.loc_clr_scheme_m4w
clrs_m4w = color_schemes.read_color_scheme(loc_clr_scheme_m4w)

params_plot_rc = {
        "font.size": 24,
        "axes.labelsize": 24,
        "legend.fontsize": 24, # 16 for pdf of `var_with_iter` plot
        "lines.linewidth": 2,
        "lines.markersize": 6,
    }
plt.rcParams.update( params_plot_rc )

#%%

suffix = "_sima" # NOTE ! use "_m4w" loads for WES 2026 paper 
# 1. "_m4w"
# 2. "_sima"

# paths / locations
results_dir = "00b_results"
script_dir = os.path.dirname(os.path.abspath(__file__))
results_path = os.path.join(script_dir, results_dir)
loc_saved_csv_data = os.path.join(results_path, "02newULS")

#%%
# load and read from saved csv file
flag_load_from_data = True

if flag_load_from_data: df_02results = pd.read_csv( loc_saved_csv_data+".csv")

#%% Loading `openFAST` hub loads from a saved file
part_loads = True 
load_fls_loads = False
# False: full loads (72e4,10) (200 Hz sampled, 60mins)
# True: part loads (72e3,11) (20 Hz sampled, 60mins)

dir_loads = "M:\\Vasudev_Gupta\\outputs_mainshaft_loads"
loc_all_loads_mat_file = os.path.join(dir_loads, "hub_loads_M4W.mat")
# TODO new
if "sima" in suffix:
    loc_all_loads_mat_file = "C:\\SIMA_M4W_loads\\all_main_shaft_loads.mat"

loc_FLS_loads_mat_file = os.path.join(dir_loads, "mainshaft_loads_FLS_new.mat")
loc_ULS_loads_mat_file = os.path.join(dir_loads, "mainshaft_loads_ULS.mat")

if part_loads: # define paths
    S_all, keys_all = load_all_mat_to_dict(loc_all_loads_mat_file)

    F_uls = np.array( [S_all['Fx_max'], S_all['Fy_max'], S_all['Fz_max']] ).reshape((3, 1))
    M_uls = np.array( [S_all['Mx_max'], S_all['My_max'], S_all['Mz_max']] ).reshape((3, 1))

else: # define paths
    if load_fls_loads: # load from paths
        Snew, keys_new = mainshaft_loads_from_mat_to_dict(
            loc_FLS_loads_mat_file, loc_ULS_loads_mat_file)
        F_uls_full = np.array( [Snew['Fx_max'], Snew['Fy_max'], Snew['Fz_mean']] ).reshape((3, 1))
        M_uls_full = np.array( [Snew['Mx_max'], Snew['My_max'], Snew['Mz_max']] ).reshape((3, 1))

# %%
# Plot hub load statistics
loc_hub_loads_stats = os.path.join(dir_loads, "hub_loads_M4W_stats")
if "sima" in suffix:
    loc_hub_loads_stats = os.path.join(results_path,
            "hub_loads" + suffix.upper() + "_stats")

analyseWTLoads.plot_ms_load_statistics(
    S_all,"tab:blue","tab:red", (15,15),
    # loc_save_plot=loc_hub_loads_stats+".pdf"
    ) 

#%%
# define `modelling_options`
opts = {}

opts["WISDEM"] = {}
opts["WISDEM"]["n_dlc"] = 1
opts["WISDEM"]["DriveSE"] = {}
# NOTE "hub": 'Hub_System' component are NOT included in the 'DrivetrainSE_M4W' component 
opts["WISDEM"]["DriveSE"]["hub"] = {}
opts["WISDEM"]["DriveSE"]["hub"]["hub_gamma"] = 2.0
opts["WISDEM"]["DriveSE"]["hub"]["spinner_gamma"] = 1.5

opts["WISDEM"]["DriveSE"]["direct"] = False
opts["WISDEM"]["DriveSE"]["use_gb_torque_density"] = True # False =(GB  optim, in-capabale)

opts["WISDEM"]["DriveSE"]["gamma_f"] = 1.35 #IEC-1, 7.6.2.2a, pg.57
opts["WISDEM"]["DriveSE"]["gamma_m"] = 1.3  #IEC-1, 7.6.2.4, pg.59
opts["WISDEM"]["DriveSE"]["gamma_n"] = 1.0  #IEC-1, 7.6.1.3, pg.55
# opts["WISDEM"]["DriveSE"]["nBins"] = 100    #used by (new) Analytical_FLS_Bearing_Life; =Number of bins for histogram MB FLS
# opts["WISDEM"]["DriveSE"]["own_hub_loads"] = False

opts["WISDEM"]["RotorSE"] = {}
opts["WISDEM"]["RotorSE"]["n_pc"] = 2 #cf. RPM_Input in drive_components.py
            # `n_pc`: Number of wind speeds to compute the power curve
opts["materials"] = {}
opts["materials"]["n_mat"] = 4

opts["flags"] = {}
dogen = opts["flags"]["generator"] = False
dohub = opts["flags"]["hub"] = False #(v)
doMBfls = opts["flags"]["mb_fls"] = True

opts["OpenFAST"] = {}
opts["OpenFAST"]["simulation"] = {}
opts["OpenFAST"]["simulation"]["DT"] = 0.05
# dir(ectory) where MS loads are stored .csv (?)
if part_loads:
    opts["OpenFAST"]["openfast_dir"] = loc_all_loads_mat_file
else:
    ValueError('Full loads not defined in openfast_dir<-OpenFAST<-modelling_options. Please define it first. jazakumAllahu khayr.')

opts["DLC_driver"] = {}
opts["DLC_driver"]["DLCs"] = [{}]
opts["DLC_driver"]["DLCs"][0]["DLC"] = "1.2"
opts["DLC_driver"]["DLCs"][0]["wind_speed"] = [ 5.,  7.,  9., 11., 13., 15., 17., 19., 21., 23.]
opts["DLC_driver"]["DLCs"][0]["probabilities"] = [0.06541262, 0.14245179, 0.14299681, 0.12940412, 0.10735197, 0.0824332, 0.05894909, 0.03942148, 0.02472593, 0.0083042]

opt_drivese = opts["WISDEM"]["DriveSE"]
# OpenFAST: containing 1. simulation DT and 2. MS loads dir
opt_openfast = opts["OpenFAST"]
# DLC: only 1 used '[0]': containing "wind_speed" and "probabilities"
opt_DLC = opts["DLC_driver"]["DLCs"][0]

#%%
# Define Loads
flag_loads_simple = False
iWSrated = 3 # index @ rated wind speed (11 m/s)
# iWSrated = [0,1,2] # prev
startTS = 1000
numTS = 100 # TODO: 100 for plots, 10000 for table comput cost

f = S_all['Fx'][startTS:startTS+numTS,iWSrated]
Fx = np.reshape(f,(1,numTS))
# segment loads for testing
if not flag_loads_simple:
    # Forces
    Fx = np.reshape(
        S_all['Fx'][startTS:startTS+numTS,4],
        (1,numTS)
        )
    Fy = np.reshape(
        S_all['Fy'][startTS:startTS+numTS,4],
        (1,numTS)
        )
    Fz = -np.reshape(                          # TODO
        S_all['Fz'][startTS:startTS+numTS,4],
        (1,numTS)
        )
    # Moments
    Mx = np.reshape(
        S_all['Mx'][startTS:startTS+numTS,4],
        (1,numTS)
        )
    My = np.reshape(
        S_all['My'][startTS:startTS+numTS,4],
        (1,numTS)
        )
    Mz = np.reshape(
        S_all['Mz'][startTS:startTS+numTS,4],
        (1,numTS)
        )
    # OLD impl
    # Fx, Fy, Fz = S_all['Fx'][:3,4], S_all['Fy'][:3,iWSrated], S_all['Fz'][:3,iWSrated]
    # Mx, My, Mz = S_all['Mx'][:3,iWSrated], S_all['My'][:3,iWSrated], S_all['Mz'][:3,iWSrated]

# test forces
else:
    myForces = np.ones((2,2)) * 5 #(3,2)
    Fx, Fy, Fz = myForces, myForces, myForces
    Mx, My, Mz = myForces, myForces, myForces

#%%[markdown]
# ### Define type of ANALYSIS_TYPE
#%%
# TODO: uncomment the desired ANALYSIS_TYPE type
# anaString = "MomentReactingFrame_nonAnalyBeam"; ANALYSIS_TYPE = 1
anaString = "MomentReacting"; ANALYSIS_TYPE = 2
# anaString = "nonMomentReacting"; ANALYSIS_TYPE = 3

#%%[markdown]
# ### Compare mb* loads (F,M) btw analy_*(s) (and Hub_* `pyFrame3DD`)
# -----------------------------------------------------------------
#%%
# define constants and parameters from saved file `df_02results`
var_dict = var_df2dict( df_02results )

# - overall
machine_rating = eval( var_dict['machine_rating'] )*1e3 # W
# - lss
L_h1 = eval( var_dict['L_h1'] ) # test: 2; converg: 0.2550491141298319
L_12 = eval( var_dict['L_12'] ) # test: 5; converg: 7.998456970161276
# - drivetrain
tilt_rad = np.deg2rad(
    eval( var_dict['tilt'] )
)
delta = eval( var_dict['delta'] )
m_carrier = eval( var_dict['carrier_mass'] )
# - materials
E_lss = eval( var_dict['lss_E'] ) # Pa = 1 N/m^2
G_lss = eval( var_dict['lss_G'] )

# %%[markdown]
# ### Bearing loads for moment-reacting bearing
# %%
s_lss = np.array( eval( var_dict['s_lss'] ) )
lss_diameter = np.array( eval( var_dict['lss_diameter'] ) )
lss_wall_thickness = np.array( eval( var_dict['lss_wall_thickness'] ) )
bear2_Dshaft = eval( var_dict['Dshaft_mb2'] )
bear2_t = eval( var_dict['Tshaft_mb2'] )
#
# mb2's lss tube section
from wisdem.commonse.cross_sections import Tube
lssMB2section = Tube(bear2_Dshaft,bear2_t)
I_lss = lssMB2section.Iyy # m^2
# bending stiffness EI
EI = E_lss*I_lss
# -- bearing torsional stiffness (Nm/rad)
k_tilt_saved = eval( var_dict['mb_fls.k_mb2'] ) # NOTE: = power-law fit estimate (below)

if ANALYSIS_TYPE == 2: k_tilting = k_tilt_saved
else: k_tilting = 0.0
# lambda
lam = (k_tilting*L_12)/(3*EI); print(f" -- lam = {lam}")
lamL = lam*L_12; print(f" -- lamL = {lamL}")
LonePlusLam = L_12*(1+lam); print(f" -- L_12(1+lam) = {LonePlusLam}")

# --- time it :)
t0_beam = time.time()
F_mb1_beam, F_mb2_beam, M_mb2_beam = ds.analytical_MBforces_EBbeam(
    Fx,Fy,Fz, Mx,My,Mz, m_carrier, delta, tilt_rad, L_h1, L_12,
    EI, k_tilting, return_M=True
)
M_mb2_beam_norm = np.hypot(M_mb2_beam[0,0,:], M_mb2_beam[1,0,:])
# --- 
t1_beam = time.time()

print(f"Beam analysis for {numTS:.0e} time steps: {t1_beam - t0_beam:.3e} seconds")

#%%[markdown]
# ### `pyFrame3DD` computation for mb* loads
#%%
# def prob model `Hub_Rotor_LSS_Frame` == NOTE: NOT USED
class test_Hub_Rotor_LSS_Frame( om.Group ):
    """
    Group containing components for the layout of the LSS components
    """
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        opt_drivese = self.options["modeling_options"]["WISDEM"]["DriveSE"]
        n_dlcs = self.options["modeling_options"]["WISDEM"]["n_dlc"]
        direct = opt_drivese["direct"]
        opt_openfast = self.options["modeling_options"]["OpenFAST"]

        # Hub_Rotor_LSS_Frame:
        self.add_subsystem(
            "lss", ds.Hub_Rotor_LSS_Frame(
                    n_dlcs=n_dlcs,
                    modeling_options=opt_drivese,
                    direct_drive=direct
                ),
                promotes=["*"]
            )
        
prob = om.Problem(reports=False)
prob.model = test_Hub_Rotor_LSS_Frame(modeling_options=opts)
prob.setup()
prob.model.list_inputs();

# parse needed inputs
# - overall
prob['upwind'] = eval( var_dict['upwind'] )
# - rotor system
prob['hub_system_mass'] = eval( var_dict['hub_system_mass'] )
prob['hub_system_cm'] = eval( var_dict['hub_system_cm'] )
prob['hub_system_I'] = eval( var_dict['hub_system_I'] )
prob['blades_mass'] = eval( var_dict['blades_mass'] )
prob['blades_cm'] = eval( var_dict['blades_cm'] )
prob['blades_I'] = eval( var_dict['blades_I'] )
prob['s_rotor'] = eval( var_dict['s_rotor'] )
# - drivetrain
prob['tilt'] = eval( var_dict['tilt'] )
prob['s_lss'] = s_lss
prob['lss_diameter'] = lss_diameter
prob['lss_wall_thickness'] = lss_wall_thickness
prob['s_mb1'] = eval( var_dict['s_mb1'] )
prob['s_mb2'] = eval( var_dict['s_mb2'] )
prob['generator_rotor_mass'] = eval( var_dict['generator_rotor_mass'] )
prob['generator_rotor_I'] = eval( var_dict['generator_rotor_I'] )
prob['gearbox_mass'] = eval( var_dict['gearbox_mass'] )
prob['gearbox_I'] = eval( var_dict['gearbox_I'] )
prob['brake_mass'] = eval( var_dict['brake_mass'] )
prob['brake_I'] = eval( var_dict['brake_I'] )
prob['carrier_mass'] = m_carrier
prob['carrier_I'] = eval( var_dict['carrier_I'] )
prob['mb1_face_width'] = eval( var_dict['mb1_face_width'] )
prob['mb2_face_width'] = eval( var_dict['mb2_face_width'] )
# - materials
prob['lss_E'] = E_lss
prob['lss_G'] = G_lss
rho_lss = prob['lss_rho'] = eval( var_dict['lss_rho'] )
prob['lss_Xy'] = eval( var_dict['lss_Xy'] )
# - constrs
prob['shaft_deflection_allowable'] = eval( var_dict['shaft_deflection_allowable'] )
prob['shaft_angle_allowable'] = eval( var_dict['shaft_angle_allowable'] )

#%% [markdown]
# REACTIONS ON THE MAIN BEARINGS (`pyFrame3DD`)
#
# The interpretation is:
# - `1.0`: rigid translational restraint.
# - `0.0`: free rotational DOF.
# - `k_tilting`: finite rotational spring stiffness.
#%%
# --- MB1 (CRB; non-moment reacting)
# = [1.0,1.0,1.0, 0.0,0.0,0.0]
mb1_Reactions = prob['mb1_Reactions'] = eval( var_dict['mb1_Reactions'] )

# --- MB2 (TRB2; moment reacting)
# = [1.0,1.0,1.0, 0.0,1.0,1.0]
if ANALYSIS_TYPE in [1,2]:
    mb2_Reactions = [
                    1.0,1.0,1.0, # 
                    0.0,k_tilt_saved,k_tilt_saved
                ]
else:
    mb2_Reactions = [1.0,1.0,1.0, 0.0,0.0,0.0]

prob['mb2_Reactions'] = mb2_Reactions

#%%
# using prob from wisdem.Hub_* : calculate MB loads

# Init outputs
F_mb1_frame = np.zeros((4,numTS)) # x,y,z,rad
F_mb2_frame = np.zeros((4,numTS))
# M_mb1_frame = np.zeros((4,numTS)) # == 0
M_mb2_frame = np.zeros((4,numTS))
# --- time it:)
t0_hub = time.time()
# Loop over hub loads
for iF in range(numTS):
    # loads
    prob['F_aero_hub'] = np.array((
        Fx[0,iF], Fy[0,iF], Fz[0,iF]
    ))
    prob['M_aero_hub'] = np.array((
        Mx[0,iF], My[0,iF], Mz[0,iF]
    ))
    # analyse
    # prob.run_model() # TODO iff needed
    # outputs
    # - mb1
    F_mb1_frame[:3,iF] = prob['F_mb1'][:,0]
    # M_mb1_frame[:,iF] = prob['M_mb1'][:,0] # == 0
    # - mb2
    F_mb2_frame[:3,iF] = prob['F_mb2'][:,0]
    M_mb2_frame[:3,iF] = prob['M_mb2'][:,0]
# - radial forces
F_mb1_frame[3,:] = np.hypot(F_mb1_frame[1,:], F_mb1_frame[2,:])
F_mb2_frame[3,:] = np.hypot(F_mb2_frame[1,:], F_mb2_frame[2,:])
# - M_norm
M_mb2_frame[3,:] = np.hypot(M_mb2_frame[1,:], M_mb2_frame[2,:])
# --- 
t1_hub = time.time()

print(f"Hub Frame analysis for {numTS:.0e} time steps: {t1_hub - t0_hub:.3e} seconds")

#%%
# build_lss_pyframe3dd
import wisdem.pyframe3dd.pyframe3dd as frame3dd
from wisdem.drivetrainse.drive_structure import tube_prop
from wisdem.commonse import gravity

def build_lss_pyframe3dd(
        Fx,Fy,Fz, Mx,My,Mz, m_carrier, delta, tilt,
        L_h1,L_12, D_lss, t_lss,
        E,G,rho, mb1_Reactions,mb2_Reactions, RIGID=1,
        flag_ShearGeom=False
    ):
    """
    Beam configuration
    _____

    0          1          2          3  --- nodes
          0         1           2       --- elements
    |----------|----------|----------|
    0   L_h1      L_12       delta      --- lengths of elements


    Inputs
    _____
    tilt : rad
    D_lss : "lss_diameter"
    t_lss : "lss_wall_thickness"
    E : "lss_E"
    G : "lss_G"
    rho : "lss_rho"
    mb1_Reactions : "mb1_Reactions"
    mb2_Reactions : "mb2_Reactions"
    flag_ShearGeom : if to include shear deformation + geom stiffness effects in pyFrame3DD model
    
    Outputs
    _____
    results : from `pyframe3dd.run()`, with all data (forces, reactions etc.)
    """
    # -----------------------------
    # Geometry
    # -----------------------------
    x = np.array([0.0, L_h1, (L_h1+L_12), (L_h1+L_12+delta)])
    y = z = r = np.zeros_like(x)
    nnodes = len(x)

    # -----------------------------
    # Node data
    # -----------------------------
    inode = np.arange(1, nnodes+1)
    nodes = frame3dd.NodeData(inode, x, y, z, r)
    # - take out indices
    i1 = 2
    i2 = 3
    itorq = 4

    # -----------------------------
    # Elements (3 beam elements)
    # -----------------------------
    lsscyl = tube_prop(x, D_lss, t_lss)

    ielement = np.arange(1,nnodes) #elem = np.array([1, 2, 3])
    N1 = np.arange(1,nnodes)
    N2 = np.arange(2,nnodes+1)
    roll = np.zeros(nnodes - 1)
    myones = np.ones(nnodes - 1)
    # Section properties
    Ax = lsscyl.Area
    As = lsscyl.Asx
    S = lsscyl.S    #(v) bending modulus for tubular sections: line 114, cross_sections.py
    C = lsscyl.C    #(v) torsional shear constant for tubular sections: line 122, cross_sections.py
    J0 = lsscyl.J0  #(v) polar moment of inertia w.r.t. x-x axis (torsional)
    Jx = lsscyl.Ixx #(v) 2nd area moment of inertia w.r.t. y-y axis (Iyy=Izz for tubes)

    elements = frame3dd.ElementData(
            ielement, N1, N2, Ax, As, As, J0, Jx, Jx, E * myones, G * myones, roll, rho * myones
        )

    # -----------------------------
    # Boundary conditions
    # -----------------------------
    # DOF order: [Tx, Ty, Tz, Rx, Ry, Rz]; num = 6
    FREE = 0 # 1 = fixed, 0 = free
    rnode = np.r_[i1, i2, itorq] #r = np.zeros((nnodes, 6))
    Rx = np.array([mb1_Reactions[0], mb2_Reactions[0], FREE])  # (v, def) RIGID, FREE, FREE: Upwind bearing restricts translational
    Ry = np.array([mb1_Reactions[1], mb2_Reactions[1], FREE])  # (v, def) RIGID, FREE, FREE: Upwind bearing restricts translational
    Rz = np.array([mb1_Reactions[2], mb2_Reactions[2], FREE])  # (v, def) RIGID, FREE, FREE: Upwind bearing restricts translational
    Rxx = np.array([FREE, FREE, RIGID])  # (v, def) FREE, FREE, RIGID: Torque is absorbed by stator, so this is the best way to capture that
    Ryy = np.array([mb1_Reactions[4], mb2_Reactions[4], FREE])  # (v, def) FREE, RIGID, FREE: downwind bearing carry moments
    Rzz = np.array([mb1_Reactions[5], mb2_Reactions[5], FREE])  # (v, def) FREE, RIGID, FREE:  downwind bearing carry moments
    # print("LSS Bearing Reactions (Rx,Ry,Rz,Rxx,Ryy,Rzz): ", np.array((Rx,Ry,Rz,Rxx,Ryy,Rzz))) #(v) debugging
    reactions = frame3dd.ReactionData(rnode, Rx, Ry, Rz, Rxx, Ryy, Rzz, rigid=RIGID)
    

    # ------ options ------------
    shear = geom = flag_ShearGeom
    dx = 1.0
    options = frame3dd.Options(shear, geom, dx)
    # ----------------------------------- 

    # -----------------------------
    # Build frame
    # -----------------------------
    frame = frame3dd.Frame(
        nodes,
        reactions,
        elements,
        options
    )

    # -----------------------------
    # Loads
    # -----------------------------
    gy = 0.0
    gx = gravity * np.sin(tilt)
    gz = -gravity * np.cos(tilt)

    load = frame3dd.StaticLoadCase(0,0,0)
    # Hub loads at Node 1
    # GB carrier mass load at Node 4
    EL = np.array([1,4])
    # - F
    Fx_load = np.array([Fx, m_carrier*gx])
    Fy_load = np.array([Fy, m_carrier*gy])
    Fz_load = np.array([Fz, m_carrier*gz])
    # - M
    Mx_load = np.array([Mx, 0.0])
    My_load = np.array([My, 0.0])
    Mz_load = np.array([Mz, 0.0])

    load.changePointLoads(
        EL, Fx_load,Fy_load,Fz_load, Mx_load,My_load,Mz_load
    )
    frame.addLoadCase(load)

    # -----------------------------
    # Run analysis
    # -----------------------------
    # frame.write() # TODO
    displacements, forces, reactions, internalForces, mass3dd, modal = frame.run()

    return reactions, displacements

#%%
# using my func `build_lss_pyframe3dd`: calculate MB loads
flag_ShearGeom = False # TODO: user defined; False for consist. compr. with analyEBbeam
print(f" - shear = geom = {flag_ShearGeom} ")

# Init outputs
F_mb1_myframe = np.zeros((4,numTS)) # x,y,z,rad
F_mb2_myframe = np.zeros((4,numTS))
# M_mb1_myframe = np.zeros((4,numTS)) # == 0 (confirmed with pyFrame)
M_mb2_myframe = np.zeros((4,numTS))
# MB2 node number = 3
iMB2 = 3
# k_tilting node number (in the nodal reactions) = 4
ikTilt = 4
# --- time it :)
t0_frame = time.time()
# Loop over hub loads
for iF in range(numTS):
    # loads
    iFx, iFy, iFz = Fx[0,iF], Fy[0,iF], Fz[0,iF]
    iMx, iMy, iMz = Mx[0,iF], My[0,iF], Mz[0,iF]
    # analyse
    reactions, displacements = build_lss_pyframe3dd(
        iFx,iFy,iFz, iMx,iMy,iMz,
        m_carrier,delta,tilt_rad,L_h1,L_12,lss_diameter,lss_wall_thickness,
        E_lss,G_lss,rho_lss,mb1_Reactions,mb2_Reactions,RIGID=1,
        flag_ShearGeom=flag_ShearGeom
    )
    # reactions on mbs
    iDLC=0
    # - mb1
    F_mb1_myframe[:3,iF] = np.array([np.abs(reactions.Fx[iDLC,0]), reactions.Fy[iDLC, 0], reactions.Fz[iDLC, 0]])
    # M_mb1_myframe[:,iF] = np.array([reactions.Mxx[iDLC, 0], reactions.Myy[iDLC, 0], reactions.Mzz[iDLC, 0]]) # == 0 (confirmed with pyFrame)
    # - mb2
    F_mb2_myframe[:3,iF] = np.array([np.abs(reactions.Fx[iDLC, 1]), reactions.Fy[iDLC, 1], reactions.Fz[iDLC, 1]])
    # MB2 moments
    if ANALYSIS_TYPE == 3: # moment reactions
        M_mb2_myframe[:3,iF] = np.array(
            [reactions.Mxx[iDLC, 1], reactions.Myy[iDLC, 1], reactions.Mzz[iDLC, 1]]
        )
    else: # spring moments
        # Find MB2 node index in the returned displacement array
        idx_mb2 = np.where(displacements.node[iDLC] == iMB2)[0][0]

        theta_y = displacements.dyrot[iDLC, idx_mb2]
        theta_z = displacements.dzrot[iDLC, idx_mb2]
        # - bearing constitutive law: M = k_tilting * theta
        M_mb2_myframe[1, iF] = -mb2_Reactions[ikTilt] * theta_z # Deflection in global y produces rotation about global z
        M_mb2_myframe[2, iF] = -mb2_Reactions[ikTilt] * theta_y # Deflection in global z produces rotation about global y

# - radial forces
F_mb1_myframe[3,:] = np.hypot(F_mb1_myframe[1,:], F_mb1_myframe[2,:])
F_mb2_myframe[3,:] = np.hypot(F_mb2_myframe[1,:], F_mb2_myframe[2,:])
# - M_norm
M_mb2_myframe[3,:] = np.hypot(M_mb2_myframe[1,:], M_mb2_myframe[2,:])
# --- 
t1_frame = time.time()

print(f"Frame ANALYSIS_TYPE for {numTS:.0e} time steps: {t1_frame - t0_frame:.3e} seconds")

#%%[markdown]
# ### First, check the signed components before taking magnitudes
# - Before, compared radial forces and moment magnitudes.
# - That is useful for design, but it can conceal a sign-convention error.
# - Now, check whether the components agree in magnitude and sign, or if a component is reversed.
# - Verify these signs against the `PyFrame3DD` global coordinate convention and the signs of its reported reactions.

#%%
iTS = int(numTS/2) # a representative time step with appreciable transverse loads
print("MB:\t\t Fx,\t\t Fy,\t\t Fz")

print("MB1 analytical:", F_mb1_beam[1:4, 0, iTS])
print("MB1 PyFrame:   ", F_mb1_myframe[1:4, iTS])

print("\nMB2 analytical:", F_mb2_beam[1:4, 0, iTS])
print("MB2 PyFrame:   ", F_mb2_myframe[1:4, iTS])

print("\nMB2 moment analytical:", M_mb2_beam[:, 0, iTS])
print("MB2 moment PyFrame:   ", M_mb2_myframe[1:3, iTS])

#%%[markdown]
# ## Compare computational times for MB reaction models: analy & pyframe

#%%
# Compare computational time for different number of timesteps

num_timesteps = np.array([1e0, 1e1, 1e2, 1e3, 1e4, 7.2e4, 1e5, 3.6e5])
eps = float(np.finfo(np.float64).eps)
time_beam = np.array([0.0, 0.0, 0.0, 1.054e-3, 0.003, 0.01, 0.012, 0.028])
time_frame = np.array([0.023, 0.047, 0.245, 1.8275, 19.528, 149.395, 224.399, 830.967])
time_hub = np.array([0.056, 0.197, 1.744, 18.214, 208.951, 1500.0])

# Plot computational time against the number of timesteps
fig, axs = plt.subplots(2,1,figsize=(10, 8))

# 1. linear - log plot
ax1 = axs[0]
ax1.plot(
    num_timesteps,
    time_frame,
    marker="o",
    color="k",
    linestyle="--",
    linewidth=3,
    markersize=10,
    label="structural solver (pyFrame)"
)
ax1.plot(
    num_timesteps,
    time_beam,
    marker="o",
    color="#00D400",
    linewidth=4,
    markersize=10,
    alpha=0.7, # transparent
    label="proposed analytical eqs. (EB-beam)"
)

ax1.set_xscale("log")
ax1.set_ylabel("Comput. time, " +r"$t$"+ " [s]")
ax1.set_title(
    "Computational time vs. Number of timesteps",
    y=1.02
)
ax1.grid(True, which="both", alpha=0.3)
ax1.legend(loc="upper left")

# ============================================================
# Log-log interpolation
# ============================================================

def loglog_interp(x, y, x_new):
    """
    Piecewise-linear interpolation in log10(x)-log10(y) space.

    Only positive x and y values are used.
    Interpolation is performed only within the range of
    available positive data.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)

    # Only positive values are valid for log-log interpolation
    mask = (x > 0.0) & (y > 0.0)

    x_valid = x[mask]
    y_valid = y[mask]

    # Sort in case input is not ordered
    idx = np.argsort(x_valid)
    x_valid = x_valid[idx]
    y_valid = y_valid[idx]

    # Only interpolate inside available data range
    valid_new = (
        (x_new >= x_valid.min())
        & (x_new <= x_valid.max())
    )

    y_new = np.full_like(
        x_new,
        np.nan,
        dtype=float
    )

    y_new[valid_new] = 10.0 ** np.interp(
        np.log10(x_new[valid_new]),
        np.log10(x_valid),
        np.log10(y_valid)
    )

    return y_new


# ------------------------------------------------------------
# Dense interpolation grid
# ------------------------------------------------------------

num_interp = np.logspace(
    np.log10(num_timesteps.min()),
    np.log10(num_timesteps.max()),
    300
)

time_frame_interp = loglog_interp(
    num_timesteps,
    time_frame,
    num_interp
)

time_beam_interp = loglog_interp(
    num_timesteps,
    time_beam,
    num_interp
)


# ============================================================
# Bottom: log-log plot
# ============================================================

ax2 = axs[1]

# Original data
ax2.plot(
    num_timesteps,
    time_frame,
    marker="o",
    color="k",
    linestyle="--",
    linewidth=3,
    markersize=10,
    label="structural solver (pyFrame)"
)

ax2.plot(
    num_timesteps,
    time_beam,
    marker="o",
    color="#00D400",
    linewidth=4,
    markersize=10,
    alpha=0.7,
    label="proposed analytical eqs. (EB-beam)"
)


# ------------------------------------------------------------
# Log-log interpolated trends
# ------------------------------------------------------------
""
ax2.plot(
    num_interp,
    time_frame_interp,
    color="grey",
    linestyle="-",
    linewidth=2.5,
    alpha=0.55,
    label="pyFrame log-log interpolation"
)

ax2.plot(
    num_interp,
    time_beam_interp,
    color="grey",
    linestyle="-",
    linewidth=2.5,
    alpha=0.55,
    label="EB-beam log-log interpolation"
)
""
# ============================================================
# Computational scaling exponent
#
# t ~ N^p
# ============================================================

def loglog_slope(x1, x2, y1, y2):
    return (
        np.log10(y2 / y1)
        / np.log10(x2 / x1)
    )


# Use the final positive interval
p_frame = loglog_slope(
    x1=num_timesteps[-4],
    x2=num_timesteps[-1],
    y1=time_frame[-4],
    y2=time_frame[-1]
)

p_beam = loglog_slope(
    x1=num_timesteps[-4],
    x2=num_timesteps[-1],
    y1=time_beam[-4],
    y2=time_beam[-1]
)


print(
    f"pyFrame scaling exponent = {p_frame:.2f}"
)

print(
    f"EB-beam scaling exponent = {p_beam:.2f}"
)


# ============================================================
# Right-triangle showing computational scaling
# ============================================================

def add_scaling_triangle(
    ax,
    x0,
    x1,
    y0,
    p,
    color,
    linewidth_tri=2.0,
    label=None,
):
    """
    Show t ~ N^p on a log-log plot.

    Horizontal leg:
        increase in N

    Vertical leg:
        corresponding increase in computational time

    Hypotenuse:
        power-law scaling trend
    """

    # Computational time corresponding to N = x1
    y1 = y0 * (x1 / x0) ** p

    # --------------------------------------------------------
    # Horizontal leg: increase in N
    # --------------------------------------------------------
    ax.plot(
        [x0, x1],
        [y0, y0],
        color=color,
        linewidth=linewidth_tri,
    )

    # --------------------------------------------------------
    # Vertical leg: increase in computational time
    # --------------------------------------------------------
    ax.plot(
        [x1, x1],
        [y0, y1],
        color=color,
        linewidth=linewidth_tri,
    )

    # --------------------------------------------------------
    # Hypotenuse: scaling trend
    # --------------------------------------------------------
    ax.plot(
        [x0, x1],
        [y0, y1],
        color=color,
        linewidth=linewidth_tri,
    )

    # --------------------------------------------------------
    # "1" = increase in N
    # --------------------------------------------------------
    ax.text(
        x0 + (x0+x1)/10,
        y0 / 1.5,
        r"$1$",
        color=color,
        ha="center",
        va="top",
    )

    # --------------------------------------------------------
    # p = computational-cost scaling
    # --------------------------------------------------------
    ax.text(
        x1 * 1.25,
        np.sqrt(y0 * y1),
        rf"${p:.2f}$",
        color=color,
        ha="left",
        va="center",
    )

    # --------------------------------------------------------
    # Optional label
    # --------------------------------------------------------
    if label:
        ax.text(
            np.sqrt(x0 * x1),
            np.sqrt(y0 * y1) * 1.15,
            label,
            color=color,
            ha="center",
            va="bottom",
        )


# ============================================================
# pyFrame scaling triangle
# ============================================================

add_scaling_triangle(
    ax2,
    x0=1.2e3,
    x1=3.6e5,
    y0=1.0,
    p=p_frame,
    color="grey",
)


# ============================================================
# EB-beam scaling triangle
# ============================================================

add_scaling_triangle(
    ax2,
    x0=1.2e4,
    x1=3.6e5,
    y0=1.4e-3,
    p=p_beam,
    color="#00A500",
)


ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_title(
    "Log-log trend and scaling exponent" + r" ($t \sim N^p$)",
    y=1.02
)
ax2.set_xlabel("Number of timesteps, $N$")
ax2.set_ylabel("Comput. time, " +r"$t$"+ " [s]")

ax2.grid(
    True,
    which="both",
    alpha=0.3
)
# ax2.legend(loc="upper left")

plt.tight_layout()

plot_path = os.path.join(results_path,
                         "compu_times_analy_&_frame.png")
# plt.savefig(plot_path) # NOTE: saved, so don't change now 

#%%
# plot options
# --- main colors
loc_clr_scheme_m4w = color_schemes.loc_clr_scheme_m4w
clrs_m4w = color_schemes.read_color_scheme(loc_clr_scheme_m4w)
clr_Frame = "k" #clrs_m4w['Dark_Blue']
# --- line options
lineWidth_Frame = 3
lineStyle_Frame = 'dashed'
# --- labels
label_analyMB = " analytical: "
label_Frame = " structural solver: "
# ---- based on ANALYSIS_TYPE: [ analyMB, pyFrame ]
if ANALYSIS_TYPE == 1:
    lstAnaType = ["conventional non-MR", "MR"]
    clr_Beam = "#0066FF" #clrs_m4w['Aqua']

elif ANALYSIS_TYPE == 2:
    lstAnaType = ["proposed MR", "MR"]
    clr_Beam = "#00D400" #clrs_m4w['Red']

elif ANALYSIS_TYPE == 3:
    lstAnaType = ["proposed MR "+r"$(k_{\theta}=0)$","non-MR"]
    clr_Beam = "#00CDD4" #clrs_m4w['Red']
# -------------------------
# options: Journal polish
# plot rc params
params_plot_rc = {
        "font.size": 20,
        "axes.labelsize": 20,
        "legend.fontsize": 20, # 16 for pdf of `var_with_iter` plot
        "lines.linewidth": 6,
        "lines.markersize": 6,
    }
plt.rcParams.update( params_plot_rc )

#%%
# PUBLICATION plot and compare loads from analy_ and Hub_]
# F_mb1_beam.shape# = (4,1,numTS)
fig = plt.figure(figsize=(14,14))
gs = fig.add_gridspec(5, 2, hspace=0.35, wspace=0.25)
# ---- grid = mb1, mb2
#             [ ax,
#               y,
#               z,
#               rad,
#               M_norm ]
# ==== axial ====
# 0,0 = mb1
ax = fig.add_subplot(gs[0,0], frameon=False)
ax.set_title("MB1 " + r"$(\times 10^6)$")
ax.set_xticks([])
ax.set_yticks([])
ax.legend(loc="center")

# 0,1 = mb2
maxFrame = 1e6 #np.max(F_mb2_myframe[0,:])
ax = fig.add_subplot(gs[0,1])
ax.plot( F_mb2_beam[0,0,:] / maxFrame,
         color=clr_Beam )
ax.plot( F_mb2_myframe[0,:] / maxFrame,
         color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
# ax.legend()
ax.set_title("MB2 "+ r"$(\times 10^6)$")
ax.set_xticks([])
ax.set_ylabel(r'$ F_{ax} $', fontsize=24)
# ax.set_xlabel(r'$t$')

# ==== y ====
# 1,0 = mb1
# maxFrame = np.max(F_mb1_myframe[1,:])
ax = fig.add_subplot(gs[1,0])
ax.plot( F_mb1_beam[1,0,:] / maxFrame,
         color=clr_Beam )
ax.plot( F_mb1_myframe[1,:] / maxFrame,
         color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
ax.set_ylabel(r"$ F_y $", fontsize=24)
ax.set_xticks([])

# 1,1 = mb2
# maxFrame = np.max(F_mb2_myframe[1,:])
ax = fig.add_subplot(gs[1,1])
ax.plot( F_mb2_beam[1,0,:] / maxFrame,
         color=clr_Beam )
ax.plot( F_mb2_myframe[1,:] / maxFrame,
         color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
# ax3.legend()
# ax.set_title(r"$F_{y}^{mb2}$")
# ax.set_xlabel(r"$t$")
ax.set_xticks([])

# ==== z ====
# 2,0 = mb1
# maxFrame = np.max(F_mb1_myframe[2,:])
ax = fig.add_subplot(gs[2,0])
ax.plot( F_mb1_beam[2,0,:] / maxFrame,
         color=clr_Beam )
ax.plot( F_mb1_myframe[2,:] / maxFrame,
         color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
# ax3.legend()
ax.set_ylabel(r"$ F_z $", fontsize=24)
# ax.set_xlabel(r"$t$")
ax.set_xticks([])

# 2,1 = mb2
# maxFrame = np.max(F_mb2_myframe[2,:])
ax = fig.add_subplot(gs[2,1])
ax.plot( F_mb2_beam[2,0,:] / maxFrame,
         color=clr_Beam )
ax.plot( F_mb2_myframe[2,:] / maxFrame,
         color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
# ax3.legend()
# ax.set_title(r"$F_{z}^{mb2}$")
# ax.set_xlabel(r"$t$")
ax.set_xticks([])

# ==== radial ====
# 3,0 = mb1
# maxFrame = np.max(F_mb1_myframe[3,:])
ax1 = fig.add_subplot(gs[3,0])
ax1.plot( F_mb1_beam[3,0,:] / maxFrame,
         color=clr_Beam )
ax1.plot( F_mb1_myframe[3,:] / maxFrame,
         color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
# ax1.legend()
ax1.set_ylabel(r"$ F_{rad} $", fontsize=24)
ax1.set_xticks([])
ax1.set_xlabel("t [s]")

# 3,1 = mb2
# maxFrame = np.max(F_mb2_myframe[3,:])
ax1 = fig.add_subplot(gs[3,1])
ax1.plot( F_mb2_beam[3,0,:] / maxFrame,
         color=clr_Beam )
ax1.plot( F_mb2_myframe[3,:] / maxFrame,
         color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
# ax1.legend()
# ax1.set_ylabel(r"$ F, rad$")
ax1.set_xticks([])

# ==== M_norm ====
# 4,0 = mb1 == ZERO

# 4,1 = mb2
# maxFrame = np.max(M_mb2_myframe[3,:])
ax = fig.add_subplot(gs[4,1])
ax.plot( M_mb2_beam_norm / maxFrame,
         label="EBbeam", color=clr_Beam )
ax.plot( M_mb2_myframe[3,:] / maxFrame,
         label="Frame", color=clr_Frame, linestyle=lineStyle_Frame, linewidth=lineWidth_Frame )
ax.set_xlabel("t [s]")
ax.set_xticks([])
ax.set_ylabel(r'$ M_{norm} $', fontsize=24)

# ----------
fig.legend(
    [
        label_analyMB+lstAnaType[0],
        label_Frame+lstAnaType[1]
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.97),
    ncol=2,
    frameon=False
)

fig.tight_layout()

plot_path = os.path.join(results_path,
                         "mbReactions_"+anaString+".png")
# plt.savefig(plot_path) # NOTE: saved, so don't change now 

plt.show()

#%%
# ============================================================
# PUBLICATION PLOT
# Main-bearing reactions + instantaneous percentage error
#
# rows:
#   MB1: Fax | Fy | Fz
#   MB2: Fax | Fy | Fz | Frad | Mnorm
#
# col 0 = analytical vs solver reactions
# col 1 = instantaneous % error
# ============================================================

# ------------------------------------------------------------
# Helper function for instantaneous percentage error
# ------------------------------------------------------------
def instantaneous_error(analy, solver, threshold=1e-12):
    """
    Pointwise absolute relative error [%],
    using solver result as reference.

    NaN is returned where the solver value is effectively zero
    to avoid artificial error spikes.
    """
    analy = np.asarray(analy)
    solver = np.asarray(solver)

    # Ignore denominator values smaller than
    # 0.1% of the maximum solver magnitude
    eps = threshold * np.max(np.abs(solver))

    err = np.full_like(solver, np.nan, dtype=float)

    mask = np.abs(solver) > eps

    err[mask] = (
        100.0
        * np.abs(analy[mask] - solver[mask])
        / np.abs(solver[mask])
    )

    return err


def error(analy, solver, threshold=1e-3):
    analy = np.asarray(np.abs(analy))
    solver = np.asarray(np.abs(solver))

    err = np.abs((analy - solver) / solver) * 1e2
    return err


# ------------------------------------------------------------
# Data to plot
# ------------------------------------------------------------
maxFrame = 1e6

reaction_data = [

    # ---------- MB1 ----------

    {
        "bearing": "MB1",
        "name": r"$F_y$",
        "label_color": "grey",

        "analy": F_mb1_beam[1, 0, :],
        "solver": F_mb1_myframe[1, :],
        "scale": maxFrame
    },

    {
        "bearing": "MB1",
        "name": r"$F_z$",
        "label_color": "grey",

        "analy": F_mb1_beam[2, 0, :],
        "solver": F_mb1_myframe[2, :],
        "scale": maxFrame
    },

    {
        "bearing": "MB1",
        "name": r"$F_{rad}$",
        "label_color": "k",

        "analy": F_mb1_beam[3, 0, :],
        "solver": F_mb1_myframe[3, :],
        "scale": maxFrame
    },


    # ---------- MB2 ----------
    {
        "bearing": "MB2",
        "name": r"$F_{ax}$",
        "label_color": "k",

        "analy": F_mb2_beam[0, 0, :],
        "solver": F_mb2_myframe[0, :],
        "scale": maxFrame
    },

    {
        "bearing": "MB2",
        "name": r"$F_y$",
        "label_color": "grey",

        "analy": F_mb2_beam[1, 0, :],
        "solver": F_mb2_myframe[1, :],
        "scale": maxFrame
    },

    {
        "bearing": "MB2",
        "name": r"$F_z$",
        "label_color": "grey",

        "analy": F_mb2_beam[2, 0, :],
        "solver": F_mb2_myframe[2, :],
        "scale": maxFrame
    },

    {
        "bearing": "MB2",
        "name": r"$F_{rad}$",
        "label_color": "k",

        "analy": F_mb2_beam[3, 0, :],
        "solver": F_mb2_myframe[3, :],
        "scale": maxFrame
    },

    {
        "bearing": "MB2",
        "name": r"$M_{norm}$",
        "label_color": "k",

        "analy": M_mb2_beam_norm,
        "solver": M_mb2_myframe[3, :],
        "scale": maxFrame
    },
]

imp_react_data = reaction_data[2:4]
imp_react_data.extend(reaction_data[6:])

# =======================================================
# TODO: user choses which reaction to plot
# = "full" or "important"
STR_REACTIONS_TO_PLOT = "important"

# -----
if STR_REACTIONS_TO_PLOT == "full":
    TO_PLOT_REACTION_DATA = reaction_data
    box_legend = (0.5, 1.02)
    plot_background = "#FFFEDD"

elif STR_REACTIONS_TO_PLOT == "important":
    TO_PLOT_REACTION_DATA = imp_react_data
    box_legend = (0.5, 1.1)
    plot_background = "white"
    
LEN_reaction_data = int(len(TO_PLOT_REACTION_DATA))

# ============================================================
# Plot all reactions
# ============================================================

fig, axs = plt.subplots(
    LEN_reaction_data, 2,
    figsize=(11, 2*LEN_reaction_data),
    sharex="col",
    gridspec_kw={
        "hspace": 0.35,
        "wspace": 0.30
    }
)

for j, data in enumerate( TO_PLOT_REACTION_DATA ):

    analy = data["analy"]
    solver = data["solver"]
    scale = data["scale"]

    # --------------------------------------------------------
    # COLUMN 1: reaction comparison
    # --------------------------------------------------------
    ax = axs[j, 0]

    ax.plot(
        analy / scale,
        color=clr_Beam,
        label=label_analyMB + lstAnaType[0]
    )

    ax.plot(
        solver / scale,
        color=clr_Frame,
        linestyle=lineStyle_Frame,
        linewidth=lineWidth_Frame,
        label=label_Frame + lstAnaType[1]
    )

    ax.set_ylabel(
        f'{data["bearing"]} | {data["name"]}',
        color=data["label_color"], fontsize=22
    )

    bool_plot_bckgrd = False
    if any(term in data["name"] for term in ("ax", "rad", "norm")):
        bool_plot_bckgrd = True
        ax.set_facecolor(plot_background)

    # --------------------------------------------------------
    # COLUMN 2: instantaneous percentage error
    # --------------------------------------------------------
    err = instantaneous_error(analy, solver)

    ax_err = axs[j, 1]

    ax_err.plot(
        err,
        color="black",
        linewidth=2.0,
        label=f"avg.: {np.nanmean(err):.2e}%"
    )

    # 0 % line
    ax_err.axhline(
        0.0,
        color="tab:green",
        linestyle="--",
        linewidth=1.5
    )

    # 100 % line
    if np.any(err > 50.0):
        ax_err.axhline(
            100.0,
            color="tab:red",
            linestyle="--",
            linewidth=1.5
        )

    if bool_plot_bckgrd: ax_err.set_facecolor( plot_background )
    # ax_err.set_yticks( np.linspace(0.0,np.max(err),3) )
    # Scientific notation for small error values
    ax_err.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0),
        useMathText=True,
    )

    # ax_err.yaxis.get_offset_text().set_fontsize(14)

# ============================================================
# Axis labels
# ============================================================

# Since quantities are now arranged vertically,
# use labels on each row
axs[0, 0].set_title(
    r"Reactions [$\times 10^6$ N]"
)

axs[0, 1].set_title(
    "Errors [%]"
)

# x labels only on bottom row
# -- 1. column
axs[-1, 0].set_xlabel("t [s]")
axs[-1, 0].set_xticks([0, numTS]) # NOTE: for nothing, set_xticks([])
axs[-1, 0].set_xticklabels([startTS, startTS + numTS])
# -- 2. column
axs[-1, 1].set_xlabel("t [s]")
axs[-1, 1].set_xticks([0, numTS])
axs[-1, 1].set_xticklabels([startTS, startTS + numTS])


# ============================================================
# One common legend
# ============================================================

handles, labels = axs[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=box_legend,
    ncol=2,
    frameon=False
)


# ============================================================
# Optional separator between MB1 and MB2
#
# MB1 = rows 0-2
# MB2 = rows 3-7
# ============================================================
if STR_REACTIONS_TO_PLOT == "full":
    fig.add_artist(
        plt.Line2D(
            [0.001, 0.97],
            [0.625, 0.625],
            transform=fig.transFigure,
            color="#473B3BFF",
            linewidth=1.2,
            linestyle="-"
        )
    )


# ============================================================
# Layout
# ============================================================

fig.subplots_adjust(
    top=0.96,
    bottom=0.05,
    left=0.10,
    right=0.97
)


# ============================================================
# Save
# ============================================================

if 0:
    str_extn = ".png"

    plot_path = os.path.join(
        results_path,
        f"mbReacts_withErr_{anaString}_{STR_REACTIONS_TO_PLOT}{str_extn}"
    )

    fig.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

plt.show()

#%%
# Error analysis (analy_MB_EBbeam & `pyFrame3DD`)
# (https://towardsdatascience.com/time-series-forecast-error-metrics-you-should-know-cc88b8c67f27/)

# NOTE: const diff

# F_mb1_rad
fPred, fTrue = F_mb1_beam[3,0,:], F_mb1_myframe[3,:]
mape_Fmb1_rad = funcs_errors.mapError( fPred, fTrue )
std_err_Fmb1_rad = np.std(funcs_errors.absError( fPred, fTrue )) * 1e2
print(
    f"F_mb1_rad | Error %: map= {mape_Fmb1_rad}; std= {std_err_Fmb1_rad}"
)

# F_mb2_ax
fPred, fTrue = F_mb2_beam[0,0,:], F_mb2_myframe[0,:]
mape_Fmb2_ax = funcs_errors.mapError( fPred, fTrue )
std_err_Fmb2_ax = np.std(funcs_errors.absError( fPred, fTrue )) * 1e2
print(
    f"F_mb2_ax | Error %: map= {mape_Fmb2_ax}; std= {std_err_Fmb2_ax}"
)

# F_mb2_rad
fPred, fTrue = F_mb2_beam[3,0,:], F_mb2_myframe[3,:]
mape_Fmb2_rad = funcs_errors.mapError( fPred, fTrue )
std_err_Fmb2_rad = np.std(funcs_errors.absError( fPred, fTrue )) * 1e2
print(
    f"F_mb2_rad | Error %: map= {mape_Fmb2_rad}; std= {std_err_Fmb2_rad}"
)

# M_mb2_norm
if mb2_Reactions[-1] > 0.0:
    fPred, fTrue = M_mb2_beam_norm, M_mb2_myframe[3,:]
    mape_Mmb2_rad = funcs_errors.mapError( fPred, fTrue )
    std_err_Mmb2_rad = np.std(funcs_errors.absError( fPred, fTrue )) * 1e2
    print(
        f"M_mb2_rad | Error %: map= {mape_Mmb2_rad}; std= {std_err_Mmb2_rad}"
    )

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

#%%
# setup

bearing_type = "TRB2" # TODO: TRB2, SRB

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
# ### Uncertainty in Cr of TRB2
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
