# %% [markdown]
# # _Main bearing-shaft assembly (MBSA) optimization_
# using `WISDEM-DrivetrainSE`: single component optimization (as suggested by `WEIS` ppt)
# 
# ### current version:
# MBSA optimization: (`MBSA` component added to `DrivetrainSE` and used here)
#
# - objective: (1) `msa_mass` minimization (`NacelleSystemAdder`)
#
# - DVs: (4) `L_h1, L_12, lss_diameter, lss_wall_thickness`
#
# - constraints: (5) lss stresses, deflections (linear, angle), DT dims, L10 MBs FLS
#
# ### TODO:
# 1. test on all loads shape=(72e4,10); TODO: change `vals=()` in fls `om` compn's setup method
# 3. optim: add recorder to final setup
# 4. try DOE run (cf. docs), maybe in `00_testing.py`
# 
# references
# 1. 2020_Wang_NTNU - on design modelling and analysis of 10MW
# 2. IEA 15MW=baseline
# 3. Task2.1

#%%
# imports
import os
import numpy as np
import openmdao.api as om
import matplotlib.pyplot as plt
import time
# import scipy.io as sio # --- not used in here, but within imports
# import pickle
import pandas as pd
import pickle
import scipy.io as sio

# %%
from wisdem.drivetrainse.drivetrain import DriveMaterials, MBSA

from wisdem.drivetrainse.hub import Hub_System
from wisdem.drivetrainse.gearbox import Gearbox

import wisdem.drivetrainse.layout as lay

import wisdem.drivetrainse.drive_components as dc

import wisdem.drivetrainse.drive_structure as ds

from wisdem.commonse.utilities import get_recorder_results, mainshaft_loads_from_mat_to_dict, load_all_mat_to_dict, pdf_norm_int_using_cdf
from wisdem.commonse.fileIO import save_data, load_data, var_df2dict
from wisdem.commonse.cross_sections import Tube
import Drive4Wind.utilities.utilities_drivetrain as utilsDT

# %%
# ### Define flags (TODO: user defined, based on case being analysed)
suffix = "_sima" # _noMBfls
# 1. "_m4w"
# 2. "_m4w_noMBfls"
# 3. "_sima"            # NOTE: GRADIENT BASED (SLSQP)
# 4. "_sima_gfo"        # NOTE: GRADIENT FREE  (LN_COBYLA)
# 5. "_sima_noMBfls"
# 6. "_sima_doe"        # NOTE: DOE (LHS)

# Optimization flags
# -- GBO: gradient based optimizer
flag_opt_GBO = False
# -- GFO: gradient free optimizer
flag_opt_GFO = False
# -- DOE: design of experiments
flag_DOE = False
DOE_NUM_SAMPLES = 4

# Parametric study
flag_study_parametric = True
param_for_study = "LDT".lower() # "MB" (types) / "LDT" (desvars of system)
meth_Peq = "DEL".lower()        # Method: "LRD" or "DEL"

# post-processing results
record_cases = False    #TODO: add in final setup (full problem)
flag_save_new_data = False
flag_load_from_data = True
flag_save_doe_data = False
plot_cases = True      #NOTE: saved, not changing now (commented)
flag_scaling_show_browser = False
make_xdsm, xdsm_type = False, "html"       # html-show or detailed pdf

# -------------------------------------------------
if param_for_study.lower() == "ldt": MaxIter=5 * 5
else: MaxIter=5 * 4

# Loading `openFAST` hub loads from a saved file
script_dir = os.path.dirname(os.path.abspath(__file__))
# TODO: dont even need to do this now, coz `Load_Own_Hub_Loads` component does it internally and outputs the needed loads for the DT component. So, can just set `own_hub_loads=True` in `modelling_options` and not worry about loading the loads here in the script. JazakumAllahu khayr.
part_loads = True 
load_fls_loads = False
# False: full loads (72e4,10) (200 Hz sampled, 60mins)
# True: part loads (72e3,11) (20 Hz sampled, 60mins)
dir_loads = "M:\\Vasudev_Gupta\\outputs_mainshaft_loads"
loc_all_loads_mat_file = os.path.join(dir_loads, "hub_loads_M4W.mat")
# SIMA loads
# - below: both are the same; 1st. in C: main folder, 2nd. coopy for reproducability
if "sima" in suffix:
    # loc_all_loads_mat_file = "C:\\SIMA_M4W_loads\\all_main_shaft_loads.mat"
    loc_all_loads_mat_file = os.path.join( script_dir, "all_main_shaft_loads.mat")
# UNUSED below:
loc_FLS_loads_mat_file = os.path.join(dir_loads, "mainshaft_loads_FLS_full.mat")
loc_ULS_loads_mat_file = os.path.join(dir_loads, "mainshaft_loads_ULS.mat")

#%%
# ### Defining results directory and files
results_dir = "02_results"
results_path = os.path.join(script_dir, results_dir)
os.makedirs(results_path, exist_ok=True)

# base case turbine csv
basecaseCSVpath = os.path.join(
    os.path.dirname(os.path.dirname(script_dir)),
    "02_reference_turbines","M4W_production_runs","outputs",
    "basecase_NOoptim.csv")
basecaseDF = pd.read_csv(basecaseCSVpath)
basecaseDict = var_df2dict(basecaseDF)

# outputs
loc_doe = os.path.join(results_path, "DOE_recorded.sql")
loc_n2 = os.path.join(results_path, "n2.html")
loc_scaling_report = os.path.join(results_path, 'scaling_report.html')
loc_save_data = os.path.join(results_path, "02"+suffix)
if flag_load_from_data: loc_load_saved_data = os.path.join(results_path, "02"+suffix) # 02newULS
loc_xdsm = os.path.join(results_path, 'xdsm_02')

loc_DOEcsv_MBtype = os.path.join(results_path, "DOE_MBtype_test.csv")
loc_latex_DOE_MBtype = os.path.join(results_path, "DOE_MBtype_test.tex")

# - DOE on desvars
cases_doe_path = os.path.join(results_path, "cases_doe")
os.makedirs(cases_doe_path, exist_ok=True)

loc_doe_csv_data = os.path.join( results_path,
        f"DOE_desvars{suffix}-samples_{DOE_NUM_SAMPLES}.csv"
        )

# Record results?
if record_cases:
    print(" ---- Recording cases using `SqliteRecorder` ---- ")
    loc_cases = os.path.join(results_path,
        "cases_recorded_"+meth_Peq+suffix+".sql")
    if os.path.exists( loc_cases ):
        os.remove( loc_cases )

#%% Loading `openFAST` hub loads from a saved file
if part_loads: # define paths
    S_all, keys_all = load_all_mat_to_dict(loc_all_loads_mat_file)

else: # define paths
    if load_fls_loads: # load from paths
        Snew, keys_new = mainshaft_loads_from_mat_to_dict(
            loc_FLS_loads_mat_file, loc_ULS_loads_mat_file)

# %% [markdown]
# ### Defining options (`modelling_options`), flags
#%%
# define `modelling_options`
# TODO: probabs check with wind site
from utilities_drivetrain import define_modeling_options_dict_for_drivetrainSE as defModelOpts
opts = defModelOpts(loc_all_loads_mat_file)

probabs = opts["DLC_driver"]["DLCs"][0]["probabilities"]

gamma_f = opts["WISDEM"]["DriveSE"]["gamma_f"]
gamma_m = opts["WISDEM"]["DriveSE"]["gamma_m"]
gamma_n = opts["WISDEM"]["DriveSE"]["gamma_n"]
gamma = gamma_f * gamma_m * gamma_n

doMBfls = opts["flags"]["mb_fls"]
if "nombfls" in suffix.lower(): doMBfls = opts["flags"]["mb_fls"] = False
dohub = opts["flags"]["hub"]
dogen = opts["flags"]["generator"]

# %% [markdown]
# ### Defining the model `problem class`:
#%%
# as an openMDAO group that uses DrivetrainSE classes as components
class LSS_layout( om.Group ):
    """
    Group containing components for the layout of the LSS components
    """
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        opt_drivese = self.options["modeling_options"]["WISDEM"]["DriveSE"]
        # OpenFAST: containing 1. simulation DT and 2. MS loads dir
        opt_openfast = self.options["modeling_options"]["OpenFAST"]
        # DLC: only 1 used '[0]': containing "wind_speed" and "probabilities"
        opt_DLC = self.options["modeling_options"]["DLC_driver"]["DLCs"][0]

        n_dlcs = self.options["modeling_options"]["WISDEM"]["n_dlc"]
        direct = opt_drivese["direct"]
        if direct:
            gearbox_torque_density = 0.0
        else:
            gearbox_torque_density = opt_drivese["gearbox_torque_density"]
            
        dogen = self.options["modeling_options"]["flags"]["generator"]
        n_pc = self.options["modeling_options"]["WISDEM"]["RotorSE"]["n_pc"]
        flag_hub = self.options["modeling_options"]["flags"]["hub"]
        doMBfls = self.options["modeling_options"]["flags"]["mb_fls"]

        # print flag information
        print("=== Problem 'LSS_layout' setting up ===")
        print(f"flag info: doMBfls={doMBfls}, gearbox_torque_density={gearbox_torque_density}, dogen={dogen}, flag_hub={flag_hub}, direct={direct}")

        # self.set_input_defaults("machine_rating", units="kW")
        #self.set_input_defaults("hvac_mass_coeff", 0.025, units="kg/kW/m")

        # Materials prep
        self.add_subsystem(
            "mat",
            DriveMaterials(direct=direct, n_mat=self.options["modeling_options"]["materials"]["n_mat"]),
                promotes=["*"]
            )
        # - for 'layout' component: need = lss_rho, bedplate_rho, hss_rho 

        # Before the layout, need to do these first
        # 1. hub system (perf hub system optimization)
        if flag_hub: # bypass rn, TODO later
            self.add_subsystem(
                "hub", Hub_System(modeling_options=opt_drivese["hub"]),
                    promotes=["*"]
                )
        
        # # 2. gearbox
        self.add_subsystem(
            "gear", Gearbox(direct_drive=direct, gearbox_torque_density=gearbox_torque_density),
                promotes=["*"]
            )

        # Layout (just discretization of DT and each compn, output 's_drive', etc.)
        #if not direct:
        self.add_subsystem(
            'layout', lay.GearedLayout(),
                promotes=["*"]
            )
        
        # Main Bearings
        self.add_subsystem("bear1", dc.MainBearing_withDerivatives())
        self.add_subsystem("bear2", dc.MainBearing_withDerivatives())
        # -connecting = GearedLayout -to- bear(1,2) (NEW) # (PR #718)
        self.connect("D_shaft_mb1", "bear1.D_shaft") #DONE: impl later
        self.connect("D_shaft_mb2", "bear2.D_shaft") #DONE: impl later
        
        # Hub_Rotor_LSS_Frame:
        self.add_subsystem(
            "lss", ds.Hub_Rotor_LSS_Frame(n_dlcs=n_dlcs, modeling_options=opt_drivese),
                promotes=["*"]
            )
        # -connecting = bear(1,2) -to- Hub_Rotor_LSS_Frame (NEW)
        self.connect("bear1.face_width", "mb1_face_width") # mb_fw(s) shifted from GearedLayout to Hub_* to avoid cycle
        self.connect("bear2.face_width", "mb2_face_width")
        self.connect("bear1.mb_Reactions", "mb1_Reactions")
        self.connect("bear2.mb_Reactions", "mb2_Reactions")
        
        # FLS MBs (Analytical)
        if doMBfls:
            self.add_subsystem(
                "mb_fls", ds.Analytical_FLS_Bearing_Life(
                    modeling_options=opt_drivese,
                    openfast_options=opt_openfast,
                    dlc_options=opt_DLC
                    ),
                promotes_inputs=["L_h1","L_12", "rated_rpm","lifetime","carrier_mass","tilt","s_lss","lss_E","D_shaft_mb2","Tshaft_mb2"],
                promotes_outputs=["constr_L10_mb1","constr_L10_mb2"]
            )
            # -connecting = bear(1,2) -to- Analy_*
            self.connect("bear2.mb_p", "mb_fls.p_mb") # same for both MBs ---
            self.connect("bear2.mb_X1", "mb_fls.X1_mb")
            self.connect("bear2.mb_Y1", "mb_fls.Y1_mb")
            self.connect("bear2.mb_X2", "mb_fls.X2_mb")
            self.connect("bear2.mb_Y2", "mb_fls.Y2_mb")
            self.connect("bear2.mb_k", "mb_fls.k_mb2") # ---
            self.connect("bear1.mb_Cr", "mb_fls.Cr_mb1")
            self.connect("bear2.mb_Cr", "mb_fls.Cr_mb2")


        # # Final tallying (mass summation)
        self.add_subsystem(
            "misc", dc.MiscNacelleComponents(direct_drive=direct),
            promotes=["*"]
            )
        self.add_subsystem(
            "nac", dc.NacelleSystemAdder(direct_drive=direct),
            promotes=["*"]
            )
        # self.add_subsystem("rna", dc.RNA_Adder(), promotes=["*"])
        # -connecting = bear(1,2) -to- NacelleSystemAdder
        self.connect("bear1.mb_mass", "mb1_mass")
        # self.connect("bear1.mb_cm", "mb1_cm")
        self.connect("bear1.mb_I", "mb1_I")
        self.connect("bear2.mb_mass", "mb2_mass")
        # self.connect("bear2.mb_cm", "mb2_cm")
        self.connect("bear2.mb_I", "mb2_I")

        # # Bedplate_IBeam_Frame:
        # self.add_subsystem(
        #     "bed", ds.Bedplate_IBeam_Frame(modeling_options=opt_drivese, n_dlcs=n_dlcs),
        #         promotes=["*"]
        #     )
        # -connecting = bear(1,2) -to- Bedplate_*
        # self.connect("bear1.mb_max_defl_ang", "mb1_max_defl_ang")
        # self.connect("bear2.mb_max_defl_ang", "mb2_max_defl_ang")

        if False:
            # Hub_Rotor_LSS_Frame: components required =
            # 1. brake system
            self.add_subsystem(
                "brake", dc.Brake(direct_drive=direct),
                    promotes=["*"]
                )
            
            # 2. generator
            self.add_subsystem(
                "rpm", dc.RPM_Input(n_pc=n_pc),
                    promotes=["*"]
                )
            self.add_subsystem(
                "gensimp", dc.GeneratorSimple(direct_drive=direct, n_pc=n_pc),
                    promotes=["*"]
                )

            # Hub_Rotor_LSS_Frame:
            self.add_subsystem(
                "lss", ds.Hub_Rotor_LSS_Frame(n_dlcs=n_dlcs, modeling_options=opt_drivese, direct_drive=direct),
                    promotes=["*"]
                )
            
            # MBs for defl constraints
            self.add_subsystem("bear1", dc.MainBearing())
            self.add_subsystem("bear2", dc.MainBearing())

            # TODO: add HSS_Frame: perform HSS side optimization

            # Bedplate_IBeam_Frame:
            self.add_subsystem(
                "bed", ds.Bedplate_IBeam_Frame(modeling_options=opt_drivese, n_dlcs=n_dlcs),
                    promotes=["*"]
                )
            
            # NacelleSystemAdder: for nacelle_mass #TODO: add later
            # - NOTE: yaw_mass default (0.0) used, coz dc.YawSystem not included (dc.Electronics also, for transformer_ and converter_mass)
            self.add_subsystem(
                "nac", dc.NacelleSystemAdder(direct_drive=direct),
                    promotes=["*"]
                )

            # Output-to-input connections
            # = mat -to- hub
            if flag_hub:
                self.connect("bedplate_rho", ["pitch_system.rho", "spinner.metal_rho"])
                self.connect("bedplate_Xy", ["pitch_system.Xy", "spinner.Xy"])
                self.connect("bedplate_mat_cost", "spinner.metal_cost")
                self.connect("hub_rho", "hub_shell.rho")
                self.connect("hub_Xy", "hub_shell.Xy")
                self.connect("hub_mat_cost", "hub_shell.metal_cost")
                self.connect("spinner_rho", "spinner.composite_rho")
                self.connect("spinner_Xt", "spinner.composite_Xt")
                self.connect("spinner_mat_cost", "spinner.composite_cost")

            # self.connect("hub_rho", "rho_castiron")
            # self.connect("spinner_rho", "rho_fiberglass")

# %%
# ### Setup the problem
# Define the problem
prob = om.Problem(reports=False)

# Define the model
prob.model = MBSA(modeling_options=opts) # an instance of the LSS_layout problem defined above

# %%
# ### Optimization / DOE setup
# If performing optimization, set up the optimizer and settings
# - NOTE: all 3 need gradient information
# - OSError: 'lss' <class Hub_Rotor_LSS_Frame>: Error calling compute(), exception: access violation reading 0x000001CB530B5FB0

if flag_opt_GBO:
    print("=== running GBO ===")
    # Choose the (GBO) optimizer to use
    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options["optimizer"] = "SLSQP"
    prob.driver.options["tol"] = 1e-6 # comment to default (1e-6?)
    prob.driver.options["maxiter"] = MaxIter
    prob.driver.options["disp"] = True
    prob.driver.options["debug_print"] = ["desvars", "objs", "nl_cons", "ln_cons"]
    # prob.driver.options # disp for debugging
    # prob.set_solver_print(level=2)

    if record_cases:
        recorder = om.SqliteRecorder( loc_cases )
        prob.driver.add_recorder( recorder=recorder )

elif flag_opt_GFO:
    print("=== running GFO ===")
    # GFO: gradient free optimizer
    # ---- Simple GA (Genetic Alg.)
    # prob.driver = om.SimpleGADriver()
    # ---- Evolution
    # prob.driver = om.DifferentialEvolutionDriver()
    # prob.driver.options['max_gen'] = 400
    # prob.driver.options['Pc'] = 0.5
    # prob.driver.options['F'] = 0.5
    # ---- NSGA2
    # from wisdem.optimization_drivers.nsga2_driver import NSGA2Driver
    # prob.driver = NSGA2Driver()
    # prob.driver.options["max_gen"] = 200
    # prob.driver.options["run_parallel"] = True
    # prob.driver.options["procs_per_model"] = 2 # TODO
    # ---- NLopt COBYLA
    from wisdem.optimization_drivers.nlopt_driver import NLoptDriver
    prob.driver = NLoptDriver()
    prob.driver.options["optimizer"] = "LN_COBYLA"
    # ---- options
    prob.driver.options["debug_print"] = ["desvars", "objs", "nl_cons", "ln_cons"]
    # OSError: 'lss' <class Hub_Rotor_LSS_Frame>: Error calling compute(), exception: access violation reading 0x000001CB530B5FB0

    if record_cases:
        recorder = om.SqliteRecorder( loc_cases )
        prob.driver.add_recorder( recorder=recorder )

elif flag_DOE: #NOTE: running 194 mins! on my PC for 10 levels x 4 DVs (khayr insha'Allah)
               # TAKES HOUR(S), with just 10 levels !!!!!!!!!!!! why?
    # NOTE: OLD ----
    # print("=== running DOE ===")
    # prob.driver = om.DOEDriver(om.FullFactorialGenerator(levels=10))
    # recorder = om.SqliteRecorder( loc_doe )
    # prob.driver.add_recorder( recorder )
    # ----

    print(f"=== running DOE: {DOE_NUM_SAMPLES} samples ===\n")

    prob.driver = om.DOEDriver(
        om.LatinHypercubeGenerator(
            samples=DOE_NUM_SAMPLES,
            criterion="centermaximin"
            )
    )

    if record_cases:
        recorder = om.SqliteRecorder(loc_cases)
        prob.driver.add_recorder(recorder)

        # recorder.record_viewer_data = False
        # prob.driver.recording_options["includes"] = ["*"]

else:
    print("=== running analysis only (`run_model()`) ===")

#%%
# setup optimization: objs, desvars, cons
BOUNDS_DESVARS = { # TODO user defined
    "L_h1": (0.1, 1.0),
    "L_12": (1.0, 5.0),
    "lss_diameter": (1.0, 5.0),
    "lss_wall_thickness": (4e-3, 0.6),
}

CONSTRAINTS_LIST = [
    "constr_lss_vonmises",
    "constr_shaft_angle",
    "constr_shaft_deflection",
    "constr_L10_mb1",
    "constr_L10_mb2"
]

if flag_opt_GBO or flag_opt_GFO or flag_DOE:
    # Add objective
    prob.model.add_objective("msa_mass", ref=1e6)               #DONE: 'msa_mass' minimization
    
    # Add design variables
    prob.model.add_design_var("L_h1",
        lower=BOUNDS_DESVARS["L_h1"][0], upper=BOUNDS_DESVARS["L_h1"][1],
        ref=BOUNDS_DESVARS["L_h1"][1], ref0=BOUNDS_DESVARS["L_h1"][0]
    )
    prob.model.add_design_var("L_12",
        lower=BOUNDS_DESVARS["L_12"][0], upper=BOUNDS_DESVARS["L_12"][1],
        ref=BOUNDS_DESVARS["L_12"][1], ref0=BOUNDS_DESVARS["L_12"][0]
    )
    # prob.model.add_design_var("delta", lower=0.1, upper=5.0, ref=5.0, ref0=0.1)
    prob.model.add_design_var("lss_diameter",
        lower=BOUNDS_DESVARS["lss_diameter"][0], upper=BOUNDS_DESVARS["lss_diameter"][1],
        ref=BOUNDS_DESVARS["lss_diameter"][1], ref0=BOUNDS_DESVARS["lss_diameter"][0]
    )
    prob.model.add_design_var("lss_wall_thickness",
        lower=BOUNDS_DESVARS["lss_wall_thickness"][0], upper=BOUNDS_DESVARS["lss_wall_thickness"][1],
        ref=1.0, ref0=BOUNDS_DESVARS["lss_wall_thickness"][0]
    ) #DONE: scaled so driver sees lb=0, ub=1 (why? 0.05 causes probs)

    # if flag_DOE: pass # DOE: no constraints
    
    # Add constraints
    
    # 1. von Mises stress util
    prob.model.add_constraint("constr_lss_vonmises", upper=1.0)         #DONE: add next
    
    # 2. deflection (main bearing: max perm is angle, + fls) #NOTE: scaling is better
    prob.model.add_constraint("constr_shaft_deflection", upper=1.0)#, ref=1e-2)     #DONE: add next
    prob.model.add_constraint("constr_shaft_angle", upper=1.0, ref=1e-3)          #DONE: add next
    if doMBfls:
        prob.model.add_constraint("constr_L10_mb1", lower=1.0)
        prob.model.add_constraint("constr_L10_mb2", lower=1.0)

    # 3. target overhang and hub height
    # prob.model.add_constraint("constr_length", lower=0.0)               #DONE: add later
    # prob.model.add_constraint("constr_height", lower=0.0, ref=1e1)               #DONE: add later
    prob.model.add_constraint("constr_Lh1_MB1fw", lower=0.0)#, ref=1e1)            #DONE: add later
    prob.model.add_constraint("constr_L12_MBsFW", lower=0.0)#, ref=1e0)            #DONE: add later
    # prob.model.add_constraint("constr_del_MB2fw", lower=0.0)#, ref=1e0)            #TODO: add later
    # prob.model.add_constraint("L_lss", upper=7.0)#, ref=1e0)            #TODO: add later

# %%
# Setup the problem
prob.setup()

#%%[markdown]
### pyXDSM trial
#%%
if make_xdsm:
    from omxdsm import write_xdsm
    write_xdsm(
        prob,
        filename=loc_xdsm,
        out_format= xdsm_type, # html or pdf
        show_browser=True,
        quiet=False,
        output_side='left',
        include_indepvarcomps=False,
        class_names=False
    )
# -----

# %%[markdown]
# Print objectives, design variables, and constraints in a concise readable form

print("\n=== All needed inputs to the model ===\n")
# for name, meta in prob.model.list_inputs(out_stream=None, val=False):
#     print(name)
prob.model.list_inputs();

print("\n=== All outputs from the model ===\n")
# for name, meta in prob.model.list_outputs(out_stream=None, val=False):
#     print(name)
prob.model.list_outputs();

# %% [markdown]
# ### Defining input values
# after calling `prob.setup()` (on the openMDAO `prob` defined) and before calling `prob.run_driver()`
#%%

INIT_DESVARS = {
    "L_h1": 0.1, #(def: 0.5), 4.25; converg: 0.264
    "L_12": 2.0, #(def: 2.0), 7.1; converg: 6.936
    "lss_diameter": np.array([3.0, 3.0]), #(def:2.0), 4.0; converg: np.array([2.907, 1.679])
    "lss_wall_thickness": np.array([0.1, 0.1]) #(def:0.1), 0.3; converg: np.array([0.006, 0.123])
}

if not flag_load_from_data:
    print(" user defined prob vars")
    # ==== 1. High-level Inputs ====
    machine_rating = float(basecaseDict["drivese.machine_rating"])
    prob.set_val("machine_rating",machine_rating,"kW")
    D_rotor = prob["rotor_diameter"] = float(basecaseDict["drivese.rotor_diameter"])
    prob["rated_torque"] = float(basecaseDict["drivese.rated_torque"]) # 21.3 * 1e6 # Nm
    # prob["minimum_rpm"] = 5
    rated_rpm = prob["rated_rpm"] = float(basecaseDict["drivese.rated_rpm"]) #7.56
    prob["lifetime"] = float(basecaseDict["drivese.lifetime"]) #design life in years ('lifetime' from WEIS, WindIO)

    prob["upwind"] = True
    prob["D_top"] = float(basecaseDict["drivese.D_top"]) #tower top diameter
    prob["hub_diameter"] = float(basecaseDict["drivese.hub_diameter"])
    prob["overhang"] = float(basecaseDict["drivese.overhang"]) #ref.2
    prob["tilt"] = float(basecaseDict["drivese.tilt"]) #[deg] ref.3

    # ==== Loading `openFAST` hub loads from a saved file ====
    # Loads assignment (ULS, FLS)
    #
    # ## ULS load loads (xD), input to Analy_*
    # - NOTE: these are predscribed 50-yr extremes from extr DLCs (5.1,6.1,6.3) 
    # prob["F_aero_hub"] = np.array([5.3995*1e6, 1.3697*1e6, 5.5742*1e6]).reshape((3, 1))
    # prob["M_aero_hub"] = np.array([5.2515*1e7, 1.0747*1e8, 9.9481*1e7]).reshape((3, 1))
    # TODO: change here for testing
    # 1. partial loads (S_all)
    if part_loads:
        prob['F_aero_hub'] = np.array( [S_all['Fx_max'], S_all['Fy_max'], S_all['Fz_max']] ).reshape((3, 1))
        prob['M_aero_hub'] = np.array( [S_all['Mx_max'], S_all['My_max'], S_all['Mz_max']] ).reshape((3, 1))
    # 2. full loads (Snew)
    else:
        prob['F_aero_hub'] = np.array( [Snew['Fx_max'], Snew['Fy_max'], Snew['Fz_mean']] ).reshape((3, 1))
        prob['M_aero_hub'] = np.array( [Snew['Mx_max'], Snew['My_max'], Snew['Mz_max']] ).reshape((3, 1))

    # ## FLS load loads (xD), input to Analy_*; (72e4, 10)
    # TODO: change here for testing
    # 1. partial loads (S_all)
    if load_fls_loads:
        if part_loads:
            prob['Fx_FLS'],prob['Fy_FLS'],prob['Fz_FLS'] = S_all['Fx'],S_all['Fy'],S_all['Fz']
            prob['Mx_FLS'],prob['My_FLS'],prob['Mz_FLS'] = S_all['Mx'],S_all['My'],S_all['Mz']
            prob['rot_speed'] = S_all['rot_speed']
            prob['mean_wind_speed'] = S_all['mean_wind_speed'][0]
            prob['Time'] = S_all['Time'][0]
        # 2. full loads (Snew)
        else:
            prob['Fx_FLS'],prob['Fy_FLS'],prob['Fz_FLS'] = Snew['Fx'],Snew['Fy'],Snew['Fz']
            prob['Mx_FLS'],prob['My_FLS'],prob['Mz_FLS'] = Snew['Mx'],Snew['My'],Snew['Mz']
            prob['rot_speed'] = Snew['rot_speed']
            prob['mean_wind_speed'] = Snew['ws']
            prob['Time'] = Snew['Time']

    # TODO: make nice PPT with flow/chart of om.Problem here
    # TODO: update using pCrunch's rainflow
    # ---

    # ==== 2. Blade properties and hub design options ====
    # - cf. `opts["flags"]["hub"]`

    # Hub_Rotor_LSS_Frame inputs
    # TODO: from made4wind_geared (IEA-15MW = ref), change to made4wind specs
    if True: #NOTE: True with `Hub_*`
        blade_mass = float(basecaseDict["drivese.blade_mass"]) #65250 # from ref.2, tab. ES-2 (= made4wind specs also)
        n_blades = 3
        prob["blades_mass"] = float(basecaseDict["drivese.blades_mass"]) #n_blades * blade_mass
        prob["blades_cm"] = float(basecaseDict["drivese.blades_cm"])
        prob["blades_I"] = eval(basecaseDict["drivese.blades_I"])

        # if run HUB module within DrivetrainSE
        # # - mostly False so not taken from base case
        if dohub:
            prob["flange_t2shell_t"] = 6.0
            prob["flange_OD2hub_D"] = 0.6
            prob["flange_ID2flange_OD"] = 0.8
            prob["hub_in2out_circ"] = 1.2
            prob["hub_stress_concentration"] = 3.0
            prob["n_front_brackets"] = 5
            prob["n_rear_brackets"] = 5
            prob["clearance_hub_spinner"] = 0.5
            prob["spin_hole_incr"] = 1.2
            prob["blade_root_diameter"] = 5.2

            prob["n_blades"] = 3
            prob["blade_mass"] = 65252.0
            prob["blades_mass"] = prob["n_blades"] * prob["blade_mass"]
            prob["blades_cm"] = 2.46175
            prob["blades_I"] = np.r_[3.48453857e+08, 1.74226928e+08, 1.74226928e+08, np.zeros(3)]

            prob["pitch_system.BRFM"] = 26648449.0
            prob["pitch_system_scaling_factor"] = 0.75

            prob["spinner_gust_ws"] = 70.0

        else:
            # run made4wind_geared.py with flag_opt_GBO = false and copy the following values from drivetrain_example.csv
            prob["hub_system_mass"] = float(basecaseDict["drivese.hub_system_mass"]) # 190e3; from ref.2, tab. 5-1
            prob["hub_system_cm"] = float(basecaseDict["drivese.hub_system_cm"])
            prob["hub_system_I"] = eval(basecaseDict["drivese.hub_system_I"])

    # TODO: cm & I (hub_system_ & blades_) will change with DVs (L in lss)

    # ==== 3. Drivetrain configuration and sizing inputs ====

    myones = np.ones(2)
    # - init condn for some design vars

    # Main Bearing inputs
    prob["bear1.bearing_type"] = "CRB" # 1. floating MB
    prob["bear2.bearing_type"] = "TRB2" # 2. fixed MB
    prob["bear1.mb_e"] = 0.4 # from 3.5-4.0 (TODO: find ref.)
    prob["bear2.mb_e"] = 0.4
    # prob["bear2.mb_k"] = 3.0*1e10 - 6e8 # now defined in mb, alhamdolillah
    if doMBfls:
        prob["mb_fls.e_mb"] = prob["bear2.mb_e"]
        prob["mb_fls.k_mb2"] = prob["bear2.mb_k"]

    # Layout / lss inputs
    prob["L_h1"] = INIT_DESVARS["L_h1"]
    prob["L_12"] = INIT_DESVARS["L_12"]
    prob["lss_diameter"] = INIT_DESVARS["lss_diameter"]
    prob["lss_wall_thickness"] = INIT_DESVARS["lss_wall_thickness"]

    flange_MS_length = 0.3*(D_rotor/100)**2 - 0.1*(D_rotor/100) + 0.4
    print(f"   - flange length at main-shaft = {flange_MS_length}")

    # Gearbox inputs
    # prob["L_gearbox"] = 1.5 #(v) calc in gearbox.py
    # prob["gear_configuration"] = "eee"
    # prob["planet_numbers"] = np.array([5, 3, 0]) #ref.1
    # TODO: update (GR, m, L, R) from D5.1 R3 = 51.7541, 102.3*1.1?, 3.3418, 2.1296
    prob["gear_ratio"] = (375 / rated_rpm)
    prob["gearbox_mass_user"] = 138.73*1e3 # 138.728645e3: incl housing (from DOE_GBgen_updated.csv)
    # prob["gearbox_torque_density"] = 200.0 # (cf. line 210, gearbox.py)

    prob["L_hss"] = 1.5
    prob["hss_diameter"] = 0.5 * myones
    prob["hss_wall_thickness"] = 0.1 * myones

    # Generator inputs (TODO: add compn later)
    # - needed by Bedplate_IBeam_Frame in drive_structure.py, output of HSS_Frame
    # - copied from made4wind_geared.py's output drivetrain_example.csv
    # prob["R_generator"] = 1.7999999999999998
    # prob["L_generator"] = 4.2
    # TODO: opts:
    # --- 1. input from gen design (ingeteam),
    # --- 2. maybe calc in generator.py?,
    # --- 3. 11.98398883842414 (from drivetrain_example.csv),
    # --- 4. 2.0 (drivetrain_geared) or 2.15 (drivetrain_direct)

    # TODO: Ingeteam generator dimensions
    # prob["generator_mass_user"] = 34.8*1e3 # D5.4, tab.9
    # prob["generator_radius_user"] = 2.8 / 2 # = stator outer diameter
    prob["L_generator"] = 1.550

    # === Electronics input (ING: converter, transformer)
    # converter mass = 3 Tn per 8MW conversion line (ING Bidane's email)
    # prob["converter_mass_user"] = (3*1e3*15)/8 # 5,625 [kg]
    # overall dims (est. very preliminary): TODO
    H_converter, W_converter, L_converter = 2.4, 0.8, 4.2 # [m]

    prob["drive_height"] = float(basecaseDict["drivese.drive_height"])

    # bedplate: Hub:_Rotor_LSS_Frame, Bedplate_IBeam_Frame inputs
    # prob["bedplate_flange_width"] = 1.0
    # prob["bedplate_flange_thickness"] = 0.1
    # prob["bedplate_web_thickness"] = 0.1

    # NOTE: True with `Hub_*`
    prob["shaft_deflection_allowable"] = 1e-4 # within Hub_Rotor_LSS_Frame (below): Deflections and rotations at GB attachment
    prob["shaft_angle_allowable"] = 1e-3

    # prob["stator_deflection_allowable"] = 1e-4 # within Bedplate_IBeam_Frame (below)
    # prob["stator_angle_allowable"] = 1e-3

    # ==== 4. Material properties ==== 
    #  (discrete_inputs to `DriveMaterials`)

    # DriveMaterials inputs
    prob["E_mat"] = np.c_[200e9 * np.ones(3), 205e9 * np.ones(3), 118e9 * np.ones(3), [4.46e10, 1.7e10, 1.67e10]].T
    prob["G_mat"] = np.c_[79.3e9 * np.ones(3), 80e9 * np.ones(3), 47.6e9 * np.ones(3), [3.27e9, 3.48e9, 3.5e9]].T
    prob["Xt_mat"] = np.c_[450e6 * np.ones(3), 814e6 * np.ones(3), 310e6 * np.ones(3), [6.092e8, 3.81e7, 1.529e7]].T
    # - (v, note) these would be  -np.c_-> (4,3) -.T-> (3,4) array
    prob["rho_mat"] = np.r_[7800.0, 7850.0, 7200.0, 1940.0]
    prob["Xy_mat"] = np.r_[345e6, 485e6, 265e6, 18.9e6]
    prob["wohler_exp_mat"] = 1e1 * np.ones(4)
    prob["wohler_A_mat"] = 1e1 * np.ones(4)
    prob["unit_cost_mat"] = np.r_[0.7, 0.9, 0.5, 1.9]
    # - Material assignment
    prob["lss_material"] = prob["hss_material"] = "steel_drive"
    prob["bedplate_material"] = "steel"
    prob["hub_material"] = "cast_iron"
    prob["spinner_material"] = "glass_uni"
    prob["material_names"] = ["steel", "steel_drive", "cast_iron", "glass_uni"]
    # ---
else:
    print(" loading prob vars from saved csv")
    prob = load_data( loc_load_saved_data+".csv", prob )

#%%
# ### Final check before running
print("\n=== Final input check ===\n")
prob.model.list_inputs();
om.n2(prob, outfile=loc_n2, show_browser=True);

#%%
# ### Run: Optimization / DOE / Analysis
# `_driver` (optimization) / `_model` (analysis)

t0 = time.time()

if flag_opt_GBO:
    # Run GBO or DOE
    # main GBO
    prob.model.approx_totals() # TODO.
    prob.run_driver()

elif flag_opt_GFO:
    # Run the GFO
    prob.run_driver()
    print( f" . NLopt LN_COBYLA iter count: {prob.driver.iter_count}" )

elif flag_DOE:
    # Run DOE
    prob.run_driver()

else:
    # Run the analysis
    prob.run_model()

t1 = time.time()
print(" - WISDEM run completed in,", t1-t0, "seconds")

# %%[markdown]
# # _____ Post-processing _____
#%%
# Print the results
print("F_aero_hub:")
print(" ", prob["F_aero_hub"] )
print("M_aero_hub:")
print(" ", prob["M_aero_hub"] )

print("\n--- desvars ---")

OPTIM_DESVARS = {
    "L_h1": prob["L_h1"],
    "L_12": prob["L_12"],
    "lss_diameter": prob["lss_diameter"],
    "lss_wall_thickness": prob["lss_wall_thickness"]
}

print(
    f" - L_h1 = {OPTIM_DESVARS['L_h1']},\n - L_12 = {OPTIM_DESVARS['L_12']},\n - lss_diameter = {OPTIM_DESVARS['lss_diameter']},\n - lss_wall_thickness = {OPTIM_DESVARS['lss_wall_thickness']}"
)
# [3.48132032] [1.] [4. 4.] [0.32635334 0.29289825]

def calc_constr_violation(constr_val, constr_type="upper"):
    if constr_type == "upper":
        if constr_val > 1.0:
            return constr_val - 1.0
        else:
            return 0.0
    elif constr_type == "lower":
        if constr_val < 1.0:
            return 1.0 - constr_val
        else:
            return 0.0
    else:
        raise ValueError("Invalid constraint type. Use 'upper' or 'lower'.")

print("\n--- constr ---")
constr_sigma_lss_max = np.max(prob["constr_lss_vonmises"])
sigma_lss_max = (prob["Xy_mat"][1] * constr_sigma_lss_max) / gamma
print("lss, sigma constr: ", constr_sigma_lss_max)
print(" - violation: ", calc_constr_violation(constr_sigma_lss_max, "upper"))
print(" - actual sigma val [MPa]: ", sigma_lss_max / 1e6)

if doMBfls:
    print("\nconstr_L10_mb(1,2):", prob["constr_L10_mb1"], prob["constr_L10_mb2"] )
    print(f" - violation:  MB1 = { calc_constr_violation(prob['constr_L10_mb1'], 'lower') }, MB2 = { calc_constr_violation(prob['constr_L10_mb2'], 'lower') }")
    print(" - in hrs, L10h_mb(1,2):", prob["mb_fls.L10h_mb1"], prob["mb_fls.L10h_mb2"] )
    print(" - (must be > 219150.0 hrs.)")    
#
print("\n--- obj: masses ---")
print(f"MSA mass: {prob["msa_mass"]}")

# list_driver_vars = prob.list_driver_vars()
# ==========================================================
#%%
### Recorded cases
if record_cases:
    print("\n=== Recorded cases from the optimization ===\n")
    results_dict = get_recorder_results( loc_cases, None, True )
    print(results_dict);

#%%[markdown]
# Driver scaling report 
prob.driver.scaling_report(
    outfile=loc_scaling_report,show_browser=flag_scaling_show_browser
);
#%%
if flag_save_new_data: save_data(loc_save_data, prob)

#%%[markdown]
# ### Create XDSM diagram using pyXDSM
# 1. create of the problem defined above called 'prob'
# 2. create like that shown in its docs: https://mdolab-pyxdsm.readthedocs-hosted.com/examples.html
#%%
if make_xdsm:
    # reference docs code
    from pyxdsm.XDSM import XDSM, OPT, SOLVER, FUNC, LEFT, RIGHT

    # Change `use_sfmath` to False to use computer modern
    x = XDSM(use_sfmath=True)

    #           "alias", FUNC in-build, "display text"
    x.add_system("opt", OPT, r"\text{Optimizer}")
    x.add_system("mat", FUNC, "Materials")
    x.add_system("gear", FUNC, "Gearbox")
    x.add_system("layout", FUNC, "Layout")
    x.add_system("bear1", FUNC, "MB1")
    x.add_system("bear2", FUNC, "MB2")
    x.add_system("lss", FUNC, "LSS")
    x.add_system("mb_fls", FUNC, "FLS\_MBs")
    # x.add_system("misc", FUNC, "Miscellanous")
    x.add_system("nac", FUNC, "System\_Adder")
    # inputs
    x.add_input("mat", "properties")
    x.add_input("gear", "dimensions")
    x.add_input("lss", "F^{max}, M^{max}")
    x.add_input("mb_fls", "\mathbf{F}, \mathbf{M}")
    # connect all components to the design variables "d"
    dvs = "\mathbf{d}"
    # x.connect("opt", "mat", dvs)
    # x.connect("opt", "gear", dvs)
    x.connect("opt", "layout", dvs)
    x.connect("opt", "bear1", dvs)
    x.connect("opt", "bear2", dvs)
    x.connect("opt", "lss", dvs)
    x.connect("opt", "mb_fls", dvs)
    # x.connect("opt", "misc", dvs) # TODO not connect, means rmv from prob?
    # x.connect("opt", "nac", dvs)
    # connect between components
    x.connect("mat", "lss", "properties")
    x.connect("mat", "mb_fls", "E")
    x.connect("gear", "layout", "L_{gearbox}")
    x.connect("layout", "bear1", "D_{mb1}")
    x.connect("layout", "bear2", "D_{mb2}")
    x.connect("layout", "mb_fls", "D_{mb2},t_{mb2}")
    # x.connect("bear1", "bear2")
    x.connect("bear1", "lss", "fw, \mathbf{r}")
    x.connect("bear2", "lss", "fw, \mathbf{r}")
    x.connect("bear1", "mb_fls", "C")
    x.connect("bear2", "mb_fls", "C, X, Y, k, p")
    x.connect("gear", "lss", "m_{carrier}")
    x.connect("gear", "mb_fls", "m_{carrier}")
    # -- to nac
    x.connect("layout", "nac", "m_{lss}")
    x.connect("bear1", "nac", "m_{mb1}")
    x.connect("bear2", "nac", "m_{mb2}")
    # constraints
    constr = "\mathbf{g}"
    x.connect("lss","opt", "g\_\sigma, g\_\sigma_{defl}, g\_\sigma_{ang}, g\_L_{h1,mb1}, g\_L_{12,mbs}")
    x.connect("mb_fls","opt", "g\_L_{10}^{mb1}, g\_L_{10}^{mb2}")
    # objective
    x.connect("nac","opt", "m_{msa}")
    # outputs
    x.add_output("opt", dvs+"^*", side=LEFT)
    x.add_output("lss", constr+"^*", side=LEFT)
    x.add_output("mb_fls", constr+"\_L_{10}^*", side=LEFT)
    x.add_output("nac", "f^*", side=LEFT)
    # write
    x.write(outdir=results_path,file_name="xdsm")

# ===============================================================

#%%[markdown]
# ### Plot recorded results
#%%
# main colors
from Drive4Wind.post_processing import color_schemes
loc_clr_scheme_m4w = color_schemes.loc_clr_scheme_m4w
clrs_m4w = color_schemes.read_color_scheme(loc_clr_scheme_m4w)
# -------------------------
# options: Journal polish
# plot rc params
params_plot_rc = {
        "font.size": 24,
        "axes.labelsize": 24,
        "legend.fontsize": 24, # 16 for pdf of `var_with_iter` plot
        "lines.linewidth": 2,
        "lines.markersize": 6,
    }
plt.rcParams.update( params_plot_rc )

# %%
if record_cases and plot_cases:
    print(" NOTE: DV converg iter plot for testing now; not being saved")
    # -------------------------
    # Extract and squeeze data
    # -------------------------
    res = results_dict

    msa_mass = res['msa_mass'].squeeze()
    scale_m_msa = 1e5;
    msa_mass = msa_mass / scale_m_msa

    L_12 = res['L_12'].squeeze()
    L_h1 = res['L_h1'].squeeze()

    lss_diam = res['lss_diameter']
    lss_t = res['lss_wall_thickness']

    L10_mb1 = res['constr_L10_mb1'].squeeze()
    L10_mb2 = res['constr_L10_mb2'].squeeze()

    iters = np.arange(1, len(msa_mass) + 1)
    # -------------------------
    # obj func val converg: diff in change per iter; TODO
    del_obj_func = msa_mass
    del_obj_func = del_obj_func[1:] - del_obj_func[:-1]

    # -------------------------
    # Figure and layout
    # -------------------------
    fig = plt.figure(figsize=(24, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.25, wspace=0.5)

    # ========= Row 1 (span both columns): msa_mass =========
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(iters, msa_mass,
            marker='o', linewidth=2, color= clrs_m4w["Dark_Blue"],
            label=r'$m_{msa}$')
    ax1.set_ylabel(r'Mass [$\cdot 10^2$ t]')
    # ax1.set_xlabel('Iteration')
    if flag_opt_GBO: ax1.set_xticks(iters)
    ax1.grid(True)
    ax1.legend()

    # ========= Row 2, Col 1: L_12 and 10*L_h1 =========
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(iters, 10.0 * L_h1,
            marker='s', color = clrs_m4w['Dark_Teal'],
            label=r'$L_{h1} \times 10$')
    ax2.plot(iters, L_12,
            marker='o', color = clrs_m4w['Aqua'],
            label=r'$L_{12}$')
    ax2.set_ylabel(r'Length [m]')
    # ax2.set_xlabel('Iteration')
    # ax2.set_xticks(iters)
    ax2.grid(True)
    ax2.legend()

    # ========= Row 2, Col 2: diameter and thickness =========
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(iters, lss_diam[:, 0],
            marker='o', color = clrs_m4w['Dark_Teal'],
            label=r'$D_{lss,1}$')
    ax3.plot(iters, lss_diam[:, 1],
            marker='o', color = clrs_m4w['Aqua'],
            label=r'$D_{lss,2}$')
    ax3.plot(iters, 10.0 * lss_t[:, 0],
            marker='s', color = clrs_m4w['Dark_Red'],
            label=r'$t_{lss,1} \times 10$')
    ax3.plot(iters, 10.0 * lss_t[:, 1],
            marker='s', color = clrs_m4w['Red'],
            label=r'$t_{lss,2} \times 10$')
    ax3.set_ylabel(r'Cross-section [m]')
    # ax3.set_xlabel('Iteration')
    # ax3.set_xticks(iters)
    ax3.grid(True)
    # ax3.legend(ncol=2)
    ax3.legend(loc='center left',bbox_to_anchor=(-0.5,0.5))

    # ========= Row 3 (span both columns): L10 constraints =========
    ax4 = fig.add_subplot(gs[2, :])
    ax4.plot(iters, L10_mb1,
            marker='o', linewidth=2, color = clrs_m4w['Dark_Teal'],
            label=r'$L_{10}^{mb1}$')
    ax4.plot(iters, L10_mb2,
            marker='s', linewidth=2, color = clrs_m4w['Aqua'],
            label=r'$L_{10}^{mb2}$')
    ax4.axhline(1.0, color='k', linestyle='--', linewidth=1)
    ax4.set_ylabel(r'$ g\_L_{10} $ [-]')
    ax4.set_xlabel('Optimizer function evaluations')
    if flag_opt_GBO: ax4.set_xticks(iters)
    ax4.grid(True)
    ax4.legend(loc='upper right')#,bbox_to_anchor=(1,0.5))

    # -------------------------
    # Final layout
    # -------------------------
    fig.tight_layout()

    # -------------------------
    # save
    # -------------------------
    plot_path = os.path.join(results_path,
            "vars_with_iter_"+meth_Peq+suffix+".png")
    # plt.savefig(plot_path) # NOTE: saved, so don't change now 

    plt.show()

# %% [markdown]
# ### Convergence/parametric study setup
# 1. for LDD 'inconsistency' check
# 2. for MB types / layout optimization
# - vary DVs over a grid, and record outputs


#%%
# Function to generate DOE samples
from scipy.stats import qmc

def generate_mbsa_multistart_samples(
    DOE_NUM_SAMPLES,
    bounds=BOUNDS_DESVARS,
    seed=42,
):
    """
    Generate LHS starting points for multi-start MBSA optimization.

    Parameters
    ----------
    DOE_NUM_SAMPLES : int
        Number of samples to generate for each variable pair.

    bounds : dict
        Dictionary containing the lower and upper bounds for each variable.
        For example:
        ```
        BOUNDS_DESVARS = {
            "L_h1": (0.1, 1.0),
            "L_12": (1.0, 5.0),
            "lss_diameter": (1.0, 5.0),
            "lss_wall_thickness": (4e-3, 0.6),
        }
        ```

    Returns
    -------
    samples : dict
        Dictionary containing the generated samples for each variable pair.
        ```
        {
            'L': [(L_h1, L_12), ...],
            'D': [(D_1, D_2), ...],
            't': [(t_1, t_2), ...],
        }
        ```
    """

    # Variable pairs and their corresponding bounds
    pairs = {
        'L': ('L_h1', 'L_12'),
        'D': ('lss_diameter', 'lss_diameter'),
        't': ('lss_wall_thickness', 'lss_wall_thickness'),
    }

    samples = {}

    for i, (key, variables) in enumerate(pairs.items()):

        # Bounds for the two variables
        pair_bounds = np.array([
            bounds[var] for var in variables
        ])

        # Independent LHS sampler for each pair
        sampler = qmc.LatinHypercube(
            d=2,
            seed=seed + i,
        )

        lhs = sampler.random(n=DOE_NUM_SAMPLES)

        # Scale samples to physical bounds
        lhs_scaled = qmc.scale(
            lhs,
            pair_bounds[:, 0],
            pair_bounds[:, 1],
        )

        samples[key] = [
            tuple(row) for row in lhs_scaled
        ]

    return samples

#%%
# Generate DOE samples
DOE_NUM_SAMPLES = 30 # TODO: user defined; 30 for DEL, 5 for LRD

doe_samples = generate_mbsa_multistart_samples(
    DOE_NUM_SAMPLES=DOE_NUM_SAMPLES,
    seed=42,
)

doe_samples

#%%
# Perform DOE
which_desvar = "L" # L or D or t | TODO: user defined

steps_DV = doe_samples[ which_desvar ]

if flag_study_parametric:
    print("===== parametric study =====")
    total_time = 0.0

    # ==== Initialize: Combinations to study ====
    if param_for_study.lower() == "mb":
        cases = pd.read_csv( loc_DOEcsv_MBtype )
        
        # list of tuple of bearing types from cases df
        steps_MBtype = list(zip(
            cases["bear1.bearing_type"], cases["bear2.bearing_type"]
            ))
        print(" - MB types: ", steps_MBtype);
        # length: total num of param varying steps
        len_steps = len(cases)

    elif param_for_study.lower() == "ldt":
        # print(f"- {which_desvar} DV values: {steps_DV}");

        # length: total num of param varying steps
        len_steps = len(steps_DV)

        # # Recorded cases: convergence for each parameter in study
        # each's recorded cases: save loc and dict
        loc_cases_all = [
            os.path.join(
                cases_doe_path,
                "case_"+meth_Peq+"_"+which_desvar+"_set_" + str(i) + ".sql"
            )
            for i in range(1, len_steps+1)
        ]
        loc_cases_results_all_pkl = os.path.join(
                cases_doe_path, f"results_all_{meth_Peq}_{which_desvar}.pkl"
            )
        # check is cases already exist, then no optim TODO
        # if os.path.exists(loc_cases_all[-1]): flag_opt_GBO = False
        # all's
        results_list_of_dicts = [] # array of dict(s)

    else:
        ValueError('Incorrect parameter value for the study: choose "MB" or "LDT"')

    # saving DVs+obj as outputs dict
    # - init to 0
    # - TODO: constr (size 2) are not here, so they become 1 long array
    outs_recorded = {}
    # - status/time
    outs_recorded["status_driver_exit"] = [""]*len_steps
    outs_recorded["time"] = np.zeros( (len_steps,1) )
    # - DVs
    lst_dvs = prob.driver.get_design_var_values()
    for key, val in lst_dvs.items():
        len_dv = int(val.size)
        outs_recorded[key] = np.zeros( (len_steps, len_dv) )
    # - constr
    lst_constr = prob.driver.get_constraint_values()
    for key, val in lst_constr.items():
        if key in CONSTRAINTS_LIST:
            len_constr = int(val.size)
            # print(key, len_constr) # debugging
            outs_recorded[key] = np.zeros( (len_steps, len_constr) )
    # - other masses to record
    lst_masses = ["mb1_mass", "mb2_mass", "lss_mass"]
    for key in lst_masses:
        outs_recorded[key] = np.zeros( (len_steps, 1) )
    # - objs
    name_obj = list(prob.model.get_objectives().keys())[0]
    outs_recorded[name_obj] = np.zeros((len_steps,1))
    outs_recorded

    # ==== Run parametric study loop ====
    if flag_opt_GBO:
        # set DVs and run driver
        for i in range(len_steps):
            # Initialize desvars to optim values
            prob["L_h1"] = OPTIM_DESVARS["L_h1"]
            prob["L_12"] = OPTIM_DESVARS["L_12"]
            prob["lss_diameter"] = OPTIM_DESVARS["lss_diameter"]
            prob["lss_wall_thickness"] = OPTIM_DESVARS["lss_wall_thickness"]
            
            # MB param study
            if param_for_study.lower() == "mb":
                # set MB type
                set_MBs = steps_MBtype[i]
                print(f"=== type of bearings: {set_MBs} ===")
                this_case = cases.loc[i]
                prob = utilsDT.read_df_to_prob( this_case, prob )
                print("-------------------- v ------------------")
                # set L val: DONE above
                # prob["L_h1"] = 0.3
                # prob["L_12"] = 2.0
                # prob["lss_diameter"] = np.array([2.0,2.0])
                # prob["lss_wall_thickness"] = np.array([0.1,0.1])

            # LDT param study
            elif param_for_study.lower() == "ldt":

                # loc: define for this iter
                loc_case_i = loc_cases_all[i]
                
                if os.path.exists( loc_case_i ):
                    os.remove( loc_case_i ) # TODO rmv
                if record_cases:
                    # driver: change recorder; TODO: problematic with saved sql files
                    recorder = om.SqliteRecorder( loc_case_i )
                    prob.driver.add_recorder( recorder=recorder )

                # set MB type: DONE above
                # prob["bear1.bearing_type"] = "CRB"
                # prob["bear2.bearing_type"] = "TRB2"
                # set L val
                set_DVs = steps_DV[i]
                print(f"=== ({i+1}) value of {which_desvar}: {set_DVs} ===")
                
                if which_desvar.lower() == "l":    
                    prob["L_h1"] = set_DVs[0]
                    prob["L_12"] = set_DVs[1]
                
                elif which_desvar.lower() == "d":    
                    prob["lss_diameter"] = np.array([set_DVs[0], set_DVs[1]])

                elif which_desvar.lower() == "t":    
                    prob["lss_wall_thickness"] = np.array([set_DVs[0], set_DVs[1]])
                
                print("---------- v ----------")
            
            # redef ? dia/thick :
            # prob["lss_diameter"] = myones * 4.0
            # prob["lss_wall_thickness"] = myones * 0.3

            # ---- time it ;)
            t0 = time.time()
            # ===== RUN driver (GBO) =====
            prob.model.approx_totals()
            prob.run_driver()
            # ---- time it ;)
            t1 = time.time()
            # ---- post-process
            time_optim = t1-t0
            total_time += time_optim
            status_optim = prob.driver.get_exit_status()
            print(" - ",status_optim,": MSA optim run completed in,", time_optim, "s.")
            # print( "L_h1 = ", prob["L_h1"] ) # debugging
            
            # ===== post-processing =====
            # save outputs
            # for key, val in outs_recorded.items():
            #     outs_recorded[key][i,:] = prob[key]
            outs_recorded = utilsDT.fill_case_dict_from_prob(
                                i, prob, outs_recorded, time_optim )

            # Recorded cases
            if param_for_study.lower() == "ldt" and record_cases:
                results_list_of_dicts.append(
                    get_recorder_results( loc_case_i, None, True ) #out=dict
                    )

        print(f"=> {total_time/60} mins to complete parametric/multi-start optimizations.")
# =====

#%%
# print outputs dict & save as pickle
print(outs_recorded);

# Save all recorded optimization cases (pickle) for efficient reload later iA.
if param_for_study.lower() == "ldt":
    # save new if
    if record_cases:
        with open(loc_cases_results_all_pkl, "wb") as f:
            pickle.dump(results_list_of_dicts, f, protocol=pickle.HIGHEST_PROTOCOL)
        print("\n - Saved all multistart recorder results to:", loc_cases_results_all_pkl)
    # load last saved if not
    else:
        with open(loc_cases_results_all_pkl, "rb") as f:
            results_list_of_dicts = pickle.load(f)
        print("\n - Loaded all multistart recorder results from:", loc_cases_results_all_pkl)

#%%
# funcs def: msa_mass extraction & landscape creation

from scipy.interpolate import griddata

def extract_mbsa_mass_data(results_list_of_dicts, which_desvar):
    """
    Extract initial and final design points and corresponding msa_mass
    from each optimization result dictionary.

    Returns
    -------
    x, y, mass : ndarray
        Initial and final design-variable coordinates and masses.
    """

    x, y, mass = [], [], []

    for res in results_list_of_dicts:

        if which_desvar.lower() == "l":
            x_run = np.asarray(res["L_h1"]).squeeze()
            y_run = np.asarray(res["L_12"]).squeeze()

        elif which_desvar.lower() == "d":
            x_run = np.asarray(res["lss_diameter"])[:, 0]
            y_run = np.asarray(res["lss_diameter"])[:, 1]

        elif which_desvar.lower() == "t":
            x_run = np.asarray(res["lss_wall_thickness"])[:, 0]
            y_run = np.asarray(res["lss_wall_thickness"])[:, 1]

        else:
            raise ValueError(
                "which_desvar must be 'L', 'D', or 't'."
            )

        mass_run = np.asarray(res["msa_mass"]).squeeze()

        # Initial and final indices
        indices = [0, -1]

        for idx in indices:
            x.append(float(x_run[idx]))
            y.append(float(y_run[idx]))
            mass.append(float(mass_run[idx]))

    return np.asarray(x), np.asarray(y), np.asarray(mass)


def plot_mbsa_mass_landscape(
    ax,
    x,
    y,
    mass,
    resolution=100,
    levels=20,
    cmap="Greys",
    alpha=0.45,
    interpolation_method="linear",
):
    """
    Interpolate and plot the initial MBSA mass landscape.

    The landscape is constructed from the initial design point
    and initial mass of each optimization run.
    """

    # Grid covering the sampled design-variable space
    xi = np.linspace(np.min(x), np.max(x), resolution)
    yi = np.linspace(np.min(y), np.max(y), resolution)

    X, Y = np.meshgrid(xi, yi)

    # Linear interpolation
    Z = griddata(
        points=(x, y),
        values=mass,
        xi=(X, Y),
        method=interpolation_method,
    )

    # Filled contour landscape
    contour = ax.contourf(
        X,
        Y,
        Z,
        levels=levels,
        cmap=cmap,
        alpha=alpha,
        zorder=0,
    )

    return contour

# %%
# Plot optimization paths from multi-start
flag_plot_mass_landscape_background = True # TODO: user defined
interp_methd_landscape = "cubic", # TODO: linear, cubic, nearest

# options
if flag_plot_mass_landscape_background:
    figsize = (10,8)
    plot_name_landscape = "_wLandscape"
else:
    figsize=(7,7)
    plot_name_landscape = ""

# plot 2D optim path
if (param_for_study.lower() == "ldt") and plot_cases:
    print(" NOTE: 2D multi-start converg plot for testing now; not being saved")
    
    # -------------------------
    # Figure
    # -------------------------
    fig, ax = plt.subplots(figsize=figsize)

    # -------------------------
    # Background mass landscape
    # -------------------------
    if flag_plot_mass_landscape_background:
        # Extract initial and final mass data
        x_mass, y_mass, mass = extract_mbsa_mass_data(
            results_list_of_dicts,
            which_desvar,
        )
        # Plot mass contour
        contour = plot_mbsa_mass_landscape(
            ax=ax,
            x=x_mass,
            y=y_mass,
            mass=mass / 1e3,
            resolution=100,
            interpolation_method=interp_methd_landscape,
            levels=20,
            cmap="Blues",
            alpha=0.9,
        )
        # Mass colorbar
        cbar = fig.colorbar(contour, ax=ax)
        cbar.set_label(r'$m_{MBSA}$ [t]')

    # -------------------------
    # Optimization paths
    # -------------------------
    for i, res in enumerate(results_list_of_dicts):

        if which_desvar.lower() == "l":
            L_h1 = res['L_h1'].squeeze()
            L_12 = res['L_12'].squeeze()

        elif which_desvar.lower() == "d":
            L_h1 = res['lss_diameter'][:, 0].squeeze()
            L_12 = res['lss_diameter'][:, 1].squeeze()

        elif which_desvar.lower() == "t":
            L_h1 = res['lss_wall_thickness'][:, 0].squeeze()
            L_12 = res['lss_wall_thickness'][:, 1].squeeze()

        # Optimization path
        ax.plot(
            L_h1,
            L_12,
            color='0.7',
            linewidth=2.0,
            zorder=2,
        )

        # Intermediate points
        ax.scatter(
            L_h1[:-1],
            L_12[:-1],
            color='0.7',
            s=20,
            zorder=3,
        )

        # Starting point
        ax.scatter(
            L_h1[0],
            L_12[0],
            color="k", #clrs_m4w["Aqua"],
            s=40,
            zorder=4,
            label='Start' if i == 0 else None,
        )

        # Final converged point
        ax.scatter(
            L_h1[-1],
            L_12[-1],
            color="red", #clrs_m4w["Dark_Blue"],
            marker='*',
            s=200,
            zorder=4,
            label='Converged' if i == 0 else None,
        )

    # -------------------------
    # Axes formatting
    # -------------------------
    if which_desvar.lower() == "l":
        ax.set_xlabel(r'$L_{h1}\ \mathrm{[m]}$')
        ax.set_ylabel(r'$L_{12}\ \mathrm{[m]}$')

    elif which_desvar.lower() == "d":
        ax.set_xlabel(r'$D_{lss,1}\ \mathrm{[m]}$')
        ax.set_ylabel(r'$D_{lss,2}\ \mathrm{[m]}$')

    elif which_desvar.lower() == "t":
        ax.set_xlabel(r'$t_{lss,1}\ \mathrm{[m]}$')
        ax.set_ylabel(r'$t_{lss,2}\ \mathrm{[m]}$')

    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

    # -------------------------
    # Final layout
    # -------------------------
    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(results_path,
        f"multiStart_optim_path{plot_name_landscape}{suffix}_{
            meth_Peq}_{which_desvar}.png"
    )
    # plt.savefig(plot_path) # NOTE: saved, so don't change now 
    
    plt.show()

# %%
# plot 3D optim path
if (param_for_study.lower() == "ldt") and (
    record_cases and plot_cases):
    print(" NOTE: 3D multi-start converg plot for testing now; not being saved")
    print("NOTE: matplotlib [Bug]: zlabel on 3D axes cut off when using `%matplotlib inline` in Jupyter #28117")
    # imports
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    # -------------------------
    # Figure
    # -------------------------
    fig = plt.figure(figsize=(9,8))
    ax = fig.add_subplot(111, projection='3d')

    for i, res in enumerate(results_list_of_dicts):

        # Extract & squeeze
        if which_desvar.lower() == "l":
            L_h1 = res['L_h1'].squeeze()
            L_12 = res['L_12'].squeeze()
        elif which_desvar.lower() == "d":
            L_h1 = res['lss_diameter'][:,0].squeeze()
            L_12 = res['lss_diameter'][:,1].squeeze()
        elif which_desvar.lower() == "t":
            L_h1 = res['lss_wall_thickness'][:,0].squeeze()
            L_12 = res['lss_wall_thickness'][:,1].squeeze()
        
        m_msa = res['msa_mass'].squeeze()
        msa_scale = 1e4  # 1e3: kg -> tonnes
        m_msa = m_msa / msa_scale # z_plot

        # Trajectory
        ax.plot(
            L_h1,
            L_12,
            m_msa,
            color='0.7',
            linewidth=2.0,
            zorder=1
        )

        # Intermediate points
        ax.scatter(
            L_h1[:-1],
            L_12[:-1],
            m_msa[:-1],
            color='0.7',
            s=26,
            zorder=2
        )

        # Starting point
        ax.scatter(
            L_h1[0],
            L_12[0],
            m_msa[0],
            color = clrs_m4w["Aqua"],
            s=120,
            zorder=3,
            label='Start' if i == 0 else None
        )

        # Label start with set number
        ax.text(
            L_h1[0],
            L_12[0],
            m_msa[0],
            f'{i+1}',
            # fontsize=16,
            color='k'
        )

        # Converged point
        ax.scatter(
            L_h1[-1],
            L_12[-1],
            m_msa[-1],
            color = clrs_m4w["Dark_Blue"],
            marker='x',
            s=200,
            zorder=4,
            depthshade=False,
            label='Converged' if i == 0 else None
        )

    # -------------------------
    # Axes formatting
    # -------------------------
    if which_desvar.lower() == "l":
        ax.set_xlabel(r'$L_{h1}\ \mathrm{[m]}$', labelpad=20)
        ax.set_ylabel(r'$L_{12}\ \mathrm{[m]}$', labelpad=16)
    elif which_desvar.lower() == "d":
        ax.set_xlabel(r'$D_{lss,1}\ \mathrm{[m]}$', labelpad=20)
        ax.set_ylabel(r'$D_{lss,2}\ \mathrm{[m]}$', labelpad=16)
    elif which_desvar.lower() == "t":
        ax.set_xlabel(r'$t_{lss,1}\ \mathrm{[m]}$', labelpad=20)
        ax.set_ylabel(r'$t_{lss,2}\ \mathrm{[m]}$', labelpad=16)
    ax.set_zlabel(
        r'$m_{\mathrm{MSA}}\ \cdot 10 ~\mathrm{[t]}$', labelpad=10
        )

    # ax.set_title('3D optimization convergence path')
    ax.legend(loc='best')

    # -------------------------
    # Final layout
    plt.tight_layout()
    # -------------------------
    # rotate view (via camera angles)
    # def: (30,-60), print(ax.elev, ax.azim)
    # lrd: (40,-60)
    if meth_Peq=="del": ax.view_init(elev=20, azim=-30)
    # plt.ion() # interactive
    # ------------------------
    # Save plot
    plot_path = os.path.join(results_path,
        "multiStart3D_optim_path"+suffix+"_"+meth_Peq+"_"+which_desvar+".png")
    # plt.savefig(plot_path) # NOTE: saved, so don't change now 

    plt.show()
# =============================================================

#%%
# # save in to df and csv
if flag_study_parametric and (param_for_study.lower() == "mb"):
    casesOut = cases.copy()
    for i in range(len_steps):
        casesOut = utilsDT.write_dict_to_df(casesOut,i,outs_recorded)
    # save to csv TODO
    # casesOut.to_csv(loc_DOEcsv_MBtype, index=False)

# %%[markdown]
# ### `CSV` to `LaTeX` table conversion for publication

#%%
import csv
import ast

# --------------------------------------------------
# Formatting functions
# --------------------------------------------------

def fmt(value, decimals=3):
    """Format scalar values to fixed decimal places."""
    value = float(value)

    if round(value, decimals) == 0:
        value = 0.0

    return f"{value:.{decimals}f}"


def fmt_vector(value, decimals=3):
    """Format vector values as LaTeX arrays."""
    values = ast.literal_eval(value)

    formatted = [fmt(v, decimals) for v in values]

    return "[" + r"\,".join(formatted) + "]"


def fmt_vonmises(value):
    """Format von Mises constraint: 2 decimals, except 1.0."""
    values = ast.literal_eval(value)

    formatted = [
        "1.0" if abs(float(v) - 1.0) < 1e-8
        else fmt(v, 2)
        for v in values
    ]

    return "[" + r"\,".join(formatted) + "]"


def fmt_mass(value):
    """Format masses with LaTeX thousands separators."""
    return f"{round(float(value)):,.0f}".replace(",", r"\,")


def latex_bearing_name(value):
    """Escape underscores in bearing names."""
    return value.replace("_", r"\_")


# --------------------------------------------------
# CSV to LaTeX
# --------------------------------------------------

def csv_to_latex(csv_file, tex_file):

    # Read CSV
    with open(csv_file, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        data = list(reader)

    if len(data) != 5:
        raise ValueError(
            f"Expected 5 configurations, found {len(data)}."
        )

    # Group bearing configurations
    moment_setups = [
        row for row in data
        if row["bear2.bearing_type"] == "TRB2"
    ]

    non_moment_setups = [
        row for row in data
        if row["bear2.bearing_type"] != "TRB2"
    ]

    if len(moment_setups) != 3 or len(non_moment_setups) != 2:
        raise ValueError(
            "Expected 3 moment-reacting and 2 non-moment-reacting setups."
        )

    setups = moment_setups + non_moment_setups

    # Bearing configuration names
    bearing_names = [
        latex_bearing_name(row["bear1.bearing_type"])
        + " + "
        + latex_bearing_name(row["bear2.bearing_type"])
        for row in setups
    ]

    # --------------------------------------------------
    # Table header
    # --------------------------------------------------

    lines = [
        r"\begin{table*}[hbt!]",
        r"    \centering",
        r"    \caption{ Design optimization on different main bearing configurations. \label{tab:results_MSA_MB_parametric} }",
        r"    \renewcommand{\arraystretch}{1.2}",
        r"    \begin{tabular}{ |l| *{5}{l|}}",
        r"        \hline",
        r"        - & \multicolumn{3}{|c|}{\textbf{Moment-reacting setups}} & \multicolumn{2}{|c|}{\textbf{Non-moment-reacting setups}} \\",
        r"        \hline",
        "",
        r"        $d,g,f$ & \textbf{Set 1} & \textbf{Set 2} & \textbf{Set 3} & \textbf{Set 4} & \textbf{Set 5} \\",
        "",
        "        - & "
        + " & ".join(
            r"\small " + name for name in bearing_names
        )
        + r" \\",
        r"        \hline",
        "",
        r"        % Design variables",
    ]

    # --------------------------------------------------
    # Design variables
    # --------------------------------------------------

    design_variables = [
        (r"$L_{h1}$", "L_h1", "scalar"),
        (r"$L_{12}$", "L_12", "scalar"),
        (r"$D_{lss}$", "lss_diameter", "vector"),
        (r"$t_{lss}$", "lss_wall_thickness", "vector"),
    ]

    for label, column, value_type in design_variables:

        values = [
            fmt_vector(row[column]) if value_type == "vector"
            else fmt(row[column])
            for row in setups
        ]

        lines.append(
            "        " + label + " & "
            + " & ".join(values) + r" \\"
        )

    lines.append(r"        \hline")
    lines.append("")

    # --------------------------------------------------
    # Constraints
    # --------------------------------------------------

    constraints = [
        (r"$g\_\sigma_{lss}$", "constr_lss_vonmises", "vonmises"),
        (r"$g\_\delta_{ang}$", "constr_shaft_angle", "scalar"),
        (r"$g\_\delta_{defl}$", "constr_shaft_deflection", "scalar"),
        (r"$g\_L_{10}^{mb1}$", "constr_L10_mb1", "scalar"),
        (r"$g\_L_{10}^{mb2}$", "constr_L10_mb2", "scalar"),
    ]

    for label, column, value_type in constraints:

        values = [
            fmt_vonmises(row[column]) if value_type == "vonmises"
            else fmt(row[column]) if value_type == "scalar"
            else fmt_vector(row[column])
            for row in setups
        ]

        lines.append(
            "        " + label + " & "
            + " & ".join(values) + r" \\"
        )

    # --------------------------------------------------
    # Masses
    # --------------------------------------------------

    lines.append(r"        % Masses")

    masses = [
        (r"$m_{mb1}$ [kg]", "mb1_mass"),
        (r"$m_{mb2}$ [kg]", "mb2_mass"),
        (r"$m_{lss}$ [kg]", "lss_mass"),
    ]

    for label, column in masses:

        values = [
            fmt_mass(row[column]) for row in setups
        ]

        lines.append(
            "        " + label + " & "
            + " & ".join(values) + r" \\"
        )

    lines.append(r"        \hline")
    lines.append("")

    # --------------------------------------------------
    # Objective
    # --------------------------------------------------

    lines.append(r"        % Objective")

    objective_values = [
        fmt_mass(row["msa_mass"]) for row in setups
    ]

    lines.append(
        r"        $f$ [kg] & "
        + " & ".join(objective_values) + r" \\"
    )

    lines.extend([
        r"        \hline",
        r"    \end{tabular}",
        r"\end{table*}",
    ])

    # --------------------------------------------------
    # Save .tex file
    # --------------------------------------------------

    latex_table = "\n".join(lines)

    with open(tex_file, "w", encoding="utf-8") as file:
        file.write(latex_table)

    print(f"LaTeX table saved to: {tex_file}")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__" and (param_for_study.lower() == "mb"):
    csv_to_latex(
        csv_file=loc_DOEcsv_MBtype,
        tex_file=loc_latex_DOE_MBtype
    )

#%%[markdown]
# ## CONCLUSION PLOTS FOR PUBLICATION
#%%
# ---------------------------
# LOAD DATA
# ---------------------------
df = pd.read_csv( loc_DOEcsv_MBtype ) # casesOut.copy() 
df["config"] = df["bear1.bearing_type"] + "-" + df["bear2.bearing_type"]

# Convert to tonnes
for col in ["mb1_mass", "mb2_mass", "lss_mass", "msa_mass"]:
    df[col] = df[col] / 1000.0

configs = df["config"]

# Color mapping for each configuration
COLORS_MBS = {
    "CRB-TRB2": "tab:green", #clrs_m4w["Aqua"],
    "CARB-TRB2": "darkgreen", #clrs_m4w["Teal"],
    "SRB_NL-TRB2": "lime", #clrs_m4w["Green"],
    "CARB-SRB": "darkblue", #clrs_m4w["Light_Red"],
    "SRB_NL-SRB": "aqua", #clrs_m4w["Light_Purple"],
}

#%%
# ---------------------------
# FIGURE 1: MASS DISTRIBUTION
# ---------------------------
fig, axs = plt.subplots(1, 2, figsize=(16, 10))

mb1_clrs = 3 * ["darkgreen"] + 2 * ["darkblue"]
mb2_clrs = 3 * ["tab:green"] + 2 * ["tab:blue"]
lss_clrs = 3 * ["lime"] + 2 * ["aqua"]

# --- (0,0) absolute stacked ---
axs[0].bar(configs, df["mb1_mass"],
            label="MB1", color=mb1_clrs)
axs[0].bar(configs, df["mb2_mass"], bottom=df["mb1_mass"],
            label="MB2", color=mb2_clrs)
axs[0].bar(configs, df["lss_mass"], bottom=df["mb1_mass"] + df["mb2_mass"],
            label="LSS", color=lss_clrs)
axs[0].set_ylabel("Mass [t]")
axs[0].set_yticks(np.linspace(0,250,11))
axs[0].set_title("Mass distribution (absolute)")
axs[0].set_xticklabels(configs, rotation=30)

# ---- legend
from matplotlib.patches import Patch
# Component legend
comp_handles = [
    Patch(facecolor='gray', label='MB1'),
    Patch(facecolor='lightgray', label='MB2'),
    Patch(facecolor='white', edgecolor='k', label='LSS')
]

# Support type legend
family_handles = [
    Patch(facecolor='tab:green', label='MR'),
    Patch(facecolor='tab:blue',  label='non-MR')
]

leg1 = axs[0].legend(
    handles=comp_handles,
    title="Component",
    loc='upper right'
)

axs[0].add_artist(leg1)

axs[0].legend(
    handles=family_handles,
    title="Configuration",
    loc='upper left'
)
# ----

# --- (0,1) normalized stacked ---
total = df["msa_mass"]

mb1_norm = df["mb1_mass"] / total
mb2_norm = df["mb2_mass"] / total
lss_norm = df["lss_mass"] / total

axs[1].bar(configs, mb1_norm,
            label="MB1", color=mb1_clrs)
axs[1].bar(configs, mb2_norm, bottom=mb1_norm,
            label="MB2", color=mb2_clrs)
axs[1].bar(configs, lss_norm, bottom=mb1_norm + mb2_norm,
            label="LSS", color=lss_clrs)

axs[1].set_ylabel("Mass fraction [-]")
axs[1].set_title("Mass distribution (normalized)")
axs[1].set_ylim(0, 1)
axs[1].set_xticklabels(configs, rotation=30)
plt.tight_layout()

# Save plot
plot_path = os.path.join(results_path,
    meth_Peq+"_msa_mass_distribution"+suffix+".png")
# plt.savefig(plot_path) # NOTE: saved, so don't change now 
plt.show()

#%%
# ---------------------------
# FIGURE 2: CONSTRAINT UTILIZATION HEATMAP
# ---------------------------

# take MAX of vector constraints
def max_if_array(x):
    if isinstance(x, str) and "[" in x:
        return max(np.fromstring(x.strip("[]"), sep=","))
    return x

heatmap = pd.DataFrame({
    c: df[c].apply(max_if_array) for c in CONSTRAINTS_LIST
}).T

fig2, ax2 = plt.subplots(figsize=(14, 12))

from matplotlib.colors import LinearSegmentedColormap, Normalize

# ---------------------------
# Custom colormap (physics-based)
# ---------------------------
cmap = LinearSegmentedColormap.from_list(
    "m4w_util",
    [
        (0.0,  clrs_m4w["Light_Turquoise"]),  # low (safe)
        (0.4,  clrs_m4w["Aqua"]),
        (0.7,  clrs_m4w["Green"]),
        (0.9,  clrs_m4w["Light_Red"]),
        (1.0,  clrs_m4w["Red"]),              # ✅ ACTIVE constraint
        # (1.2,  clrs_m4w["Dark_Red"])          # optional >1
    ],
    N=256
)

# Normalize so that 1.0 maps exactly to "Red"
norm = Normalize(vmin=0.0, vmax=1.2)

im = ax2.imshow(heatmap, norm=norm, aspect="auto" )#, cmap=cmap)


ax2.set_xticks(range(len(configs)))
ax2.set_xticklabels(configs, rotation=30)

ax2.set_yticks(range(len(CONSTRAINTS_LIST)))
ax2.set_yticklabels([
    r"$ {\sigma}_{lss} $",
    r"$ {\delta}_{ang} $",
    r"$ {\delta}_{defl} $",
    r"$ {L_{10}^{mb1}} $",
    r"$ {L_{10}^{mb2}} $"
], fontsize=30)

cbar = plt.colorbar(im)
cbar.set_label("Constraint utilization (-)")
cbar.set_ticks([0, 0.5, 0.9, 1.0, 1.2])
cbar.set_ticklabels(["0", "0.5", "0.9", "1.0", ">1"])

for i in range(heatmap.shape[0]):
    for j in range(heatmap.shape[1]):
        if abs(heatmap.iloc[i, j] - 1.0) < 0.02:
            ax2.text(j, i, "●", ha='center', va='center', color='black')

plt.title("Constraint "+r"$(g)$"+" utilization heatmap")
plt.tight_layout()
# Save plot
plot_path = os.path.join(results_path,
    meth_Peq+"_heatmap_constr_util"+suffix+".png")
# plt.savefig(plot_path) # NOTE: saved, so don't change now 
plt.show()

#%%
# ---------------------------
# FIGURE 3: DESIGN VARIABLES COMPARISON
# ---------------------------
fig, axs = plt.subplots(2, 2, figsize=(17, 12))
fontsize_labels = 28

# configs = df["config"]

# helper: mean if array
def mean_if_array(x):
    if isinstance(x, str) and "[" in x:
        arr = np.fromstring(x.strip("[]"), sep=",")
        return np.mean(arr)
    return x

# Extract variables
Lh1 = df["L_h1"]
L12 = df["L_12"]
# D   = df["lss_diameter"].apply(mean_if_array)
# t   = df["lss_wall_thickness"].apply(mean_if_array)

vars_data = [Lh1, L12]
titles = ["$L_{h1}$ [m]", "$L_{12}$ [m]"]

# ---- Top 2 plots: actual shaft segment lengths
# Plot loop
for ax, data, title in zip(axs.flatten()[:2], vars_data, titles):
    for i, cfg in enumerate(configs):
        ax.bar(i, data.iloc[i] , color=COLORS_MBS[cfg])
    # ax.set_title(title)
    ax.set_xticks([])
    # ax.set_xticklabels(configs, rotation=30)
    ax.set_ylabel( title, fontsize=fontsize_labels )


linewidths_ = 10
# ---- Bottom-left: actual shaft diameter
ax_D = axs[1,0]

for i, cfg in enumerate(configs):

    D_arr = np.array(eval(df["lss_diameter"].iloc[i]))

    x = [
        0,
        1 #df["L_h1"].iloc[i] + df["L_12"].iloc[i]
    ]

    ax_D.plot(
        x,
        D_arr,
        '-o',
        linewidth=linewidths_,
        markersize=linewidths_*1.5,
        color=COLORS_MBS[cfg],
        label=cfg
    )

ax_D.set_ylabel(r"$D$ [m]", fontsize=fontsize_labels)
bounds_D = BOUNDS_DESVARS["lss_diameter"]
ax_D.set_yticks(
    np.linspace(bounds_D[0],bounds_D[1],6)
)
ax_D.set_xlabel("Normalized shaft position", fontsize=fontsize_labels)
ax_D.set_xticks([0, 1])
ax_D.grid()
# ---- Bottom-right : Actual wall thickness distribution
ax_t = axs[1,1]

for i, cfg in enumerate(configs):

    t_arr = np.array(eval(df["lss_wall_thickness"].iloc[i]))

    x = [
        0,
        1 #df["L_h1"].iloc[i] + df["L_12"].iloc[i]
    ]

    ax_t.plot(
        x,
        t_arr,
        '-o',
        linewidth=linewidths_,
        markersize=linewidths_*1.5,
        color=COLORS_MBS[cfg]
    )

ax_t.set_ylabel(r"$t$ [m]", fontsize=fontsize_labels)
ax_t.set_yticks(np.linspace(0.0,0.5,6))
ax_t.set_xlabel("Normalized shaft position", fontsize=fontsize_labels)
ax_t.set_xticks([0, 1])
ax_t.grid()

# ---------------------------
# Shared legend (clean!)
# ---------------------------
handles = [plt.Rectangle((0,0),1,1,color=COLORS_MBS[k]) for k in COLORS_MBS]
labels = list(COLORS_MBS.keys())

fig.legend(
    handles, labels,
    loc="upper center",
    ncol=5,
    bbox_to_anchor=(0.5, 0.97)   # move legend down a bit
)

plt.suptitle(
    "Design variable comparison across bearing configurations",
    y=0.995                     # move title slightly up
)

plt.tight_layout(rect=[0, 0, 1, 0.88])

plt.tight_layout()
# Save plot
plot_path = os.path.join(results_path,
    meth_Peq+"_bar_compr_desvars"+suffix+".png")
# plt.savefig(plot_path) # NOTE: saved, so don't change now 
plt.show()

#%%
# ---------------------------
# FIGURE 4: PARETO SCATTER
# ---------------------------

# max constraint per config
max_constraint = heatmap.max(axis=0)

fig4, ax4 = plt.subplots(figsize=(7,7))

# Plot each configuration separately (for legend control)
for i, cfg in enumerate(configs):
    ax4.scatter(
        df["msa_mass"].iloc[i],
        max_constraint.iloc[i],
        color=COLORS_MBS[cfg],
        s=350,                 # larger markers
        edgecolors='black',    # improves visibility
        linewidths=1.0,
        label=cfg
    )

# Labels
ax4.set_xlabel("Total mass [t]")
ax4.set_ylabel("Max fatigue-life constraint [-]")
# ax4.set_title("Trade-off")

# Legend (clean, no overlap)
# ax4.legend(loc="best")
ax4.legend(
    loc="upper left",
    ncol=1,
    fontsize=20,
)

plt.tight_layout()
# Save plot
plot_path = os.path.join(results_path,
    meth_Peq+"_tradeOff_maxConstr_totalMass"+suffix+".png")
# plt.savefig(plot_path) # NOTE: saved, so don't change now
plt.show()

# --------------------------------------------------------------
# %%
# DOE post-processing || TODO: work in progress

# ---- PAIRS ----
PAIRS_DESVARS = [
    ("L_h1", "L_12"),
    ("D_1", "D_2"),
    ("t_1", "t_2"),
]

def read_doe_cases_2_df(loc_cases):

    cr = om.CaseReader(loc_cases)
    case_names = cr.list_cases("driver")

    rows = []

    for case_name in case_names:

        case = cr.get_case(case_name)

        # desvars
        # 1. L
        desvar_L = PAIRS_DESVARS[0]
        row_L = {
            desvar_L[0]: float(np.asarray(case[ desvar_L[0] ]).ravel()[0]),
            desvar_L[1]: float(np.asarray(case[ desvar_L[1] ]).ravel()[0]),
            }
        # 2. D
        desvar_D = PAIRS_DESVARS[1]
        row_D = {
            desvar_D[0]: float(np.asarray(case["lss_diameter"]).ravel()[0]),
            desvar_D[1]: float(np.asarray(case["lss_diameter"]).ravel()[1]),
            }
        # 3. t
        desvar_t = PAIRS_DESVARS[2]
        row_t = {
            desvar_t[0]: float(np.asarray( case["lss_wall_thickness"]).ravel()[0]),
            desvar_t[1]: float(np.asarray( case["lss_wall_thickness"]).ravel()[1] ),
        }

        row_constr = {}
        for constr in CONSTRAINTS_LIST:
            row_constr[ constr ] = float(
                    np.asarray(case[ constr ]).ravel()[0]
                )

        row_obj = {
            "msa_mass":
                float(np.asarray(case["msa_mass"]).ravel()[0]),
        }

        row_all = {}
        # desvars
        row_all.update( row_L )
        row_all.update( row_D )
        row_all.update( row_t )
        # obj
        row_all.update( row_obj )
        # constr
        row_all.update( row_constr )
        # all
        rows.append(row_all)

    return pd.DataFrame(rows)

#%%
if record_cases:
    df_doe = read_doe_cases_2_df(loc_cases)
    print(df_doe)

# ---- save ----
if flag_save_doe_data:
    df_doe.to_csv( loc_doe_csv_data, index=False )

if flag_load_from_data:
    # ---- DOE samples ----
    df_doe = pd.read_csv( loc_doe_csv_data )

#%%
# Plot DOE landscape function
# - in a subplot (3,2) with CONSTRAINTS_LIST on rows and PAIRS_DESVARS on columns
# - read results from the saved csv file `loc_doe_csv_data`

